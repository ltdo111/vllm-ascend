# Mooncake PD 异构 KV 传输代码速读

这份文档面向第一次读这部分代码的开发者，目标是先看懂数据流和文件边界，再深入具体实现。设计约束详见 [重构设计](mooncake_pd_heterogeneous_v2_refactor.md)。

## 先记住一句话

异构 KV 传输不是另一套 connector：Mooncake V2 仍然负责请求、rank、传输和完成生命周期；异构策略只负责协商缓存布局，并在已明确支持的布局组合上把 P 侧 KV 转成 D 侧需要的格式。

- **P / producer**：Prefill 侧，提供 KV。
- **D / consumer**：Decode 侧，通过 pull 获取 KV，并在需要时转换成自己的 cache 格式。
- **同布局**：沿用 V2 原有直接传输路径。
- **受支持的异构布局**：读取到 D 侧 staging buffer，再由对应策略完成转换。
- **未支持或不一致**：拒绝传输，不猜测布局、不静默回退。

异构模式需要 P、D 两端都启用 `kv_connector_extra_config.enable_heterogeneous_kv_transfer`，并使用受支持的 V2 pull backend。Push、MemFabric、HiSparse/SFA offload 等组合不属于这条路径。

## 一次传输怎么走

```text
P worker 注册 cache
  └─ 生成本地 KV layout 描述并放进 worker metadata
       └─ P pull scheduler 汇总各 worker/rank 的 metadata

D worker 注册 cache
  └─ 生成自己的 layout；若有匹配的目标策略，则分配并注册 staging buffer
       └─ D pull worker 向 P scheduler 发送 LayoutOffer
            └─ P scheduler 返回 producer offer + transfer metadata + route
                 └─ D policy 校验各 rank layout 并构建 TransferPlan

D 请求到达
  └─ V2 pull worker 选择 rank、组装 block bucket
       ├─ 同布局：走 V2 原有直接传输
       └─ 有匹配转换策略：Plan 映射物理页，读入 staging，再转换到 D cache
            └─ V2 原有请求完成/错误处理继续收尾
```

按代码边界看，关键阶段是：

1. **接入开关**：`mooncake/connector.py` 仅在 opt-in 时给普通 V2 pull worker 安装 `HeterogeneousTransferPolicy`；它不负责识别模型或选择 kernel。
2. **描述 cache**：`mooncake/base_worker.py` 在 cache 已注册、地址和 spec 已知后调用 policy，生成每个 worker 的 layout descriptor，并把 D 侧 staging 区加入现有 Mooncake buffer registration。
3. **交换 metadata**：D 在 `mooncake/pull_worker.py` 请求远端 metadata 时带上 `LayoutOffer`；P 的 `mooncake/pull_scheduler.py` 检查本地 worker offer 是否一致，再回传协商结果和 metadata。
4. **协商 route**：D 的 policy 校验 P 各 worker/rank 的 descriptor。相同布局返回 `None`，意味着继续使用旧路径；异构布局只有在 route registry 和 D 侧 strategy 都匹配时才生成 plan。
5. **执行传输**：`pull_worker.py` 仍处理 rank 选择、bucket、future 和 completion。若存在 plan，则调用 `map_blocks()` 和 `execute()`；否则不进入转换代码。

## 文件职责地图

| 文件 / 目录 | 读它时要找什么 |
| --- | --- |
| `mooncake/connector.py` | V2 connector 的选择、限制条件，以及何时装配异构 policy。 |
| `mooncake_sfa/connector.py` | Factory 兼容入口；按配置转到普通 V2 或 SFA worker，并拒绝 SFA/legacy 路径上不支持的异构组合。它不是第二套异构传输实现。 |
| `mooncake/base_worker.py` | 已注册 KV tensor、物理地址、metadata 和 buffer registration 的公共边界。 |
| `mooncake/pull_scheduler.py`、`mooncake/metadata.py` | P 侧 metadata 汇总、worker layout 一致性检查和 LayoutOffer 握手。 |
| `mooncake/pull_worker.py` | D 侧远端 metadata 获取、rank/block bucket、直接传输或委托 plan 执行，以及 V2 completion。 |
| `mooncake_pd_heterogeneous/transfer_layout.py` | `WorkerLayout`、`PeerLayout`、`LayoutOffer` 和 strategy/plan 协议等公共数据契约。 |
| `mooncake_pd_heterogeneous/mooncake_layout.py`、`cache_layout_adapter.py` | Layout identity、精确 source→target route，以及从真实 KV cache 生成/校验 descriptor。 |
| `mooncake_pd_heterogeneous/mooncake_heterogeneous_adapter.py` | V2 与异构包之间的 policy bridge：D 侧 staging、route 解析和 peer plan 缓存。 |
| `mooncake_pd_heterogeneous/model_layouts/` | 各模型 cache layout provider 和转换 strategy 的注册表；新模型应优先扩展这里，而非给 V2 worker 加模型分支。 |
| `mooncake_pd_heterogeneous/model_layouts/deepseek_v4_transfer.py` | DeepSeek V4 专属的 payload 选择、物理页映射和 plan 执行。 |
| `mooncake_pd_heterogeneous/mooncake_heterogeneous.py` | staging buffer 的读取、同步和已有设备转换实现；它是低层执行能力，不负责 connector 选择。 |

## 两个 connector 文件的区别

`mooncake/connector.py` 是实际的通用 V2 connector。启用开关时，它把 policy 挂到普通 `MooncakePullConnectorWorker`；V2 的 push、MemFabric、HiSparse 等不支持组合在这里拒绝。

`mooncake_sfa/connector.py` 是兼容/分流层。Factory 目前会从这里进入 `MooncakeConnectorV2`、`MooncakePullConnector` 等名字；没有 SFA offload 时，它把常规 V2 配置转给通用 connector，有 SFA offload 时才构造 SFA 专用 worker。因此这里也必须拦截两类情况：旧 `MooncakePullConnector` 入口不能承载新策略，SFA worker 也还没有异构策略接入。这里的 guard 是防止配置被错误路由，不是复制转换功能。

## 阅读或排障时从哪里开始

- **开关报错 / backend 不支持**：先看 `mooncake/connector.py` 与 `mooncake_sfa/connector.py`。
- **metadata 缺失或握手失败**：看 `base_worker.py`、`pull_scheduler.py`、`metadata.py`，确认两端都 opt-in 且各 worker/rank 描述一致。
- **route 不支持或 plan 构建失败**：看 `mooncake_layout.py`、`transfer_layout.py`、`mooncake_heterogeneous_adapter.py`，再看对应模型 strategy。
- **block/token 映射或数值转换异常**：看 `model_layouts/<model>_transfer.py` 与 `mooncake_heterogeneous.py`。
- **请求完成、失败或重试行为**：从 `pull_worker.py` 查起；不要先去改模型 strategy。

新读者建议按“`connector.py` → `base_worker.py` → `pull_scheduler.py` → `pull_worker.py` → `transfer_layout.py` → `mooncake_heterogeneous_adapter.py` → 具体 model strategy”的顺序阅读。这样先看 V2 主路径，再看异构扩展点。
diff --git a/docs/source/developer_guide/Design_Documents/index.md b/docs/source/developer_guide/Design_Documents/index.md
index 173e7ea41..173e7ea41 100644
--- a/docs/source/developer_guide/Design_Documents/index.md
+++ b/docs/source/developer_guide/Design_Documents/index.md
