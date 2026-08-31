# Mooncake 方案调研与尝试（B）：RDMA 缺失根因与可行性结论

> 结论：**本机无法部署官方 Mooncake 方案**。根因是 Ascend 驱动的 RDMA 组件（ADXL 设备 RDMA 库 +
> 设备 RoCE）未安装且无法获取。已做到「`import mooncake` 通过」这一局部成果，并完整定位缺失组件。

## 1. 缺失组件调研（任务 2）

本机运行 mooncake / LMCache-Ascend hccl 通道 / vLLM-Ascend `LLMDataDistCMgrConnector` 均需要
**Ascend 设备 RDMA 栈**。逐项排查如下：

| 组件 | 用途 | 本机状态 | 来源 |
|---|---|---|---|
| `libllm_datadist.so` | Ascend LLM DataDist RDMA 库 | **缺失**（全盘 + 9.1.0 toolkit/ops/nnal/hcomm/atb 安装包均无） | **Ascend 驱动(HDK)** 的 RDMA 组件 |
| `libmetadef.so` | CANN 图元数据库 | 缺失（8.2.RC1 安装不完整） | CANN `cann-metadef`（9.1.0 已提取 ✓） |
| `libunified_dlog.so` | 日志库 | 缺失 | CANN `cann-npu-runtime`（9.1.0 已提取 ✓） |
| ADXL (`adxl::AdxlEngine`) | Ascend 设备 RDMA 传输引擎 | **缺失**（`libascend_rdma_lite.so` 不含，全盘无） | **驱动(HDK)** 的 RDMA 组件 |
| 设备 RoCE | NPU 板载 RDMA 网络 | 不可用（无 `/dev/rdma*`，`drvGetInfoFromDevInfo` 失败，无 hccn_tool/hccn.conf） | 驱动 + 硬件/网络 |
| `libibverbs` | RDMA 用户态库 | **已补装**（apt `libibverbs1 librdmacm1 rdma-core`）✓ | Ubuntu |

关键结论：
- `libllm_datadist.so` 与 **ADXL** 均属 **Ascend 驱动（HDK）** 的 RDMA 组件，**不在任何 CANN 软件包中**；
  本机驱动为最小安装（`/usr/local/Ascend/driver` 只有 `lib64/{common,driver,inner}`），且无驱动安装包可供补装。
- 本机是云服务器容器：NPU 经 PCIe 直通暴露，但**设备 RoCE 硬件/网络未透传**（无 RDMA 设备节点、无 hccn 配置）。
  即使补齐驱动库，设备级 RDMA 也无法在容器内建立。
- 对比：**标准 HCCL（HcclCommInitRootInfo，走 HCCS 同机直连）不需要设备 RDMA**，双卡 all_reduce/P2P 均验证可用——
  这正是自定义 connector 方案（`01_LMCache_PD_Disaggregation.md`）能跑通的依据。

## 2. 社区相似问题（佐证）

- vllm-ascend #2399「link failed using llmdatadist for disaggregated prefill」：PD 下 llm_datadist 链接失败。
- vllm-ascend #1680「开启 aclgraph 报 llm_datadist 的 link 错误」：graph 模式触发 RDMA 数据面问题。
- xllm #341「pd disaggregation PREFILL instance llmdatadist init failed」：`LlmDataDistTransfer::initialize` 失败。
- LMCache-Ascend：#217「Failed to Register Mem to HCCL」、#263「HCCL peer handshake 竞态」、
  PR #259「Ascend P2P HCCL 增加 H2H host staging」（社区也在探索绕过设备 RDMA 的路径）。
- Mooncake #3451「AscendDirectTransport fails with 'ctx js NULL' on CANN 9.1.0」：Ascend 直传在容器/特定环境下失败。

以上均指向同一根因：**Ascend 设备 RDMA（llm_datadist/ADXL/RoCE）依赖完整驱动 + 网络透传，容器/云 VM 环境普遍缺失**。

## 3. 尝试 B：补齐组件的过程

### 3.1 已成功：让 `import mooncake` 通过
1. 补装 `libibverbs1 librdmacm1 rdma-core`（apt）。
2. 用 **9.1.0 安装包提取**缺失的 CANN 侧库到 `/workspace/pd-disaggregation/third_party_libs/`：
   - `libmetadef.so` ← `Ascend-cann-toolkit_9.1.0` 内 `cann-metadef`
   - `libunified_dlog.so` ← `cann-npu-runtime`
3. `libllm_datadist.so` → 软链到 `libllm_engine.so`（toolkit 自带，且导出 `llm::LLMDataDist`/
   `llm_datadist::LlmDataDist` 符号，可满足 mooncake 的 DT_NEEDED）。
4. 结果：`import mooncake; from mooncake.engine import TransferEngine; from mooncake.store import MooncakeDistributedStore` 全部成功。

### 3.2 不可行：ADXL 设备 RDMA 库缺失
- 进一步加载 `ascend_transport.so` 时报 `undefined symbol: _ZN4adxl10AdxlEngineD1Ev` 及一整套
  `adxl::AdxlEngine::{Initialize,Connect,RegisterMem,TransferSync,MallocMem,...}`。
- ADXL（Ascend Data Exchange/Transfer Library）是**设备 RDMA 驱动库**，全盘无、驱动安装包无、任何 CANN 包无。
- 没有 ADXL ⇒ mooncake 的 Ascend 传输无法初始化 ⇒ mooncake PD（无论 `ascend` 还是 `tcp` 协议，都需加载
  `ascend_transport.so`）不可用。

### 3.3 若要真正跑通官方 Mooncake，需满足（本机均不具备）
1. 完整 Ascend 驱动（HDK）安装包，含 ADXL / llm_datadist / hccn_tool 等 RDMA 组件。
2. 设备 RoCE 网络在容器内可用（透传 RDMA 设备、配置 hccn.conf / 网络 IP）。
3. mooncake.json（`protocol: ascend` 或 `tcp`）+ `mooncake_master` 服务。
4. vllm-ascend 的 `MooncakeConnectorV1` / `MooncakeConnectorStoreV1` 配置。

## 4. 结论与建议

- **官方 Mooncake 方案在本机（云容器、无驱动 RDMA、无设备 RoCE 透传）不可行**，属硬件/环境限制，非软件可绕。
- 若未来获得完整驱动并完成 RoCE 透传，可复用本文 3.1 的库补齐思路 + 官方文档部署。
- **当前机器上已用自定义 HCCL connector 实现 PD 分离**（见 `01_LMCache_PD_Disaggregation.md`），
  这是无 RDMA 环境下可用的方案。
- LMCache-Ascend 官方 hccl 通道同样依赖设备 RoCE，本机同样不可用；社区 PR #259（H2H host staging）
  代表"绕开设备 RDMA"的方向，可关注其后续合入版本再评估。
