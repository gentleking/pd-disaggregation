#!/bin/bash
# =============================================================================
# host_shm 数据面 - Decode (NPU1, :7200, kv_consumer)
# KV: 从 /dev/shm 共享内存 H2D; 控制面 ZMQ(TCP)
# =============================================================================
set -x
source /workspace/pd-disaggregation/env.sh
export PYTHONPATH=/workspace/pd-disaggregation:$PYTHONPATH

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
  --kv-transfer-config '{"kv_connector":"HcclPDConnector","kv_role":"kv_consumer","kv_ip":"0.0.0.0","kv_port":"14580","kv_connector_module_path":"pd_hccl_connector.hccl_pd_connector","kv_connector_extra_config":{"peer_host":"127.0.0.1","peer_port":"14579","transport":"host_shm","shm_size":"134217728"}}' \
  > /workspace/pd-disaggregation/logs/decode_shm.log 2>&1
