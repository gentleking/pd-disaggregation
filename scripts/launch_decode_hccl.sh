#!/bin/bash
# =============================================================================
# 启动自定义 HCCL PD 分离 - Decode (NPU 1, port 7200, kv_consumer, rank1)
# consumer 后启动，连接 producer 的 kv_port 14579
# =============================================================================
set -x
source /workspace/pd-disaggregation/env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH

# 默认使用 nodca workaround（1M 模型移除 DCA，仅 <8192 token 上下文数学等价）；可用 MODEL 覆盖
export MODEL=${MODEL:-/model/Qwen2.5-7B-Instruct-nodca}

export ASCEND_RT_VISIBLE_DEVICES=1
export VLLM_ENABLE_V1_MULTIPROCESSING=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn

python -m vllm.entrypoints.openai.api_server \
  --host 0.0.0.0 \
  --port 7200 \
  --model "$MODEL" \
  --enforce-eager \
  --no-enable-prefix-caching \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --block-size 128 \
  --max-model-len 32768 \
  --gpu-memory-utilization 0.9 \
  --kv-transfer-config '{"kv_connector":"HcclPDConnector","kv_role":"kv_consumer","kv_ip":"0.0.0.0","kv_port":"14580","kv_connector_module_path":"pd_hccl_connector.hccl_pd_connector","kv_connector_extra_config":{"peer_host":"127.0.0.1","peer_port":"14579"}}' \
  > /workspace/pd-disaggregation/logs/decode.log 2>&1
