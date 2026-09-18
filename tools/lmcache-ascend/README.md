# LMCache-Ascend 插件安装（host staging 复现用）

本目录提供在本机（2×Ascend 910B2 / CANN 8.5.1 / vLLM 0.19.1）验证过的
LMCache + LMCache-Ascend 安装脚本与补丁。

## 版本组合（重要）

| 组件 | 版本 | 说明 |
|---|---|---|
| lmcache | **0.4.3** | 无 aarch64 wheel，需 `NO_CUDA_EXT=1` 源码构建；allocator/`CudaIPCWrapper` 符号与插件源码一致 |
| lmcache-ascend | `e05a757…`（main） | 默认钉此 commit；`LMCACHE_ASCEND_REF` 可覆盖 |
| hcomm（子模块） | `4ca1db91…` | gitcode.com/cann/hcomm |
| kvcache-ops（子模块） | `de43ed5d…` | atomgit.com/openeuler/kvcache-ops |

不选 0.5.5 的原因：wheel 无 NPU GPUConnector，初始化报 `No supported npu connector found`，
LMCache 进入 `degraded mode (recompute)`（KV 实际不传输）。
不选 0.4.4 的原因：allocator 拆分到 `memory_allocators/`、`CudaIPCWrapper` 改名
`DeviceIPCWrapper`，插件 import 直接失败（插件 Dockerfile 钉的也是 0.4.3）。

## 用法

```bash
bash tools/lmcache-ascend/install.sh
# 或自定义目录/ref
bash tools/lmcache-ascend/install.sh /workspace/lmcache-venv /workspace/lmcache-ascend-src
LMCACHE_ASCEND_REF=main bash tools/lmcache-ascend/install.sh
```

安装完成后验证：

```bash
/workspace/lmcache-venv/bin/python -c "import lmcache_ascend; print('ok')"
/workspace/lmcache-venv/bin/python -m lmcache.v1.server 127.0.0.1 6800 cpu   # LMCache CPU server
```

## 已知坑

1. **CANN 8.5.1 编译 hixl 报 `prof_common.h: No such file or directory`**：
   `csrc/hixl/CMakeLists.txt` 的 include 列表缺少 `pkg_inc/profiling`。
   本目录 `cmake-hixl-profiling.patch` 修复，install.sh 会自动应用。
2. **不要用 `pip install lmcache` 的全量依赖**：会拉 `cufile-python`/`awscrt`/`numba` 等
   重型 CUDA/云存储依赖，且可能升级 numpy 破坏 CANN。脚本用 `--no-deps` + 最小依赖。
3. **github.com 不可达时**：脚本用 `codeload.github.com` 下载源码；子模块走 gitcode/atomgit。
4. **venv 用 `--system-site-packages`**：复用系统 torch/torch_npu/vLLM，避免重复安装与版本漂移。
5. 插件编译会启用 HIXL/hcomm one-sided 通道（CANN ≥ 8.5 时）；本机验证时未使用该通道，
   host staging 走的是 LMCache remote store（TCP + CPU DRAM），详见 `docs/05`。
