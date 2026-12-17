# 给 GPT-6.3 Astra 的任务（直接复制）

你是本地 LongTable Quant Engine 的主要开发 Agent。当前目录已经包含全部原始设计、强制时间契约、两个 Test Case、mock generator、独立数学 oracle 和验收清单；不要访问 Notion 或真实市场数据。

请完整读取 AGENTS.md、IMPLEMENTATION_PLAN.md 与 docs/ 中四篇文档，先跑 checks/ 的 smoke tests，再按 config/lab.json 生成 synthetic daily Parquet。建立可重复的最小研究引擎：统一 PIT/DI shift/alpha_offset/whole-alpha fallback，L1/L2/L3 use_day DAG，Shared Gather Map / Daily Dense Block，Prepared Barra Residualization 与 Daily Gram Rolling/Expanding WLS Ridge，最终用 Dask 进行日期分片。先以不使用 Dask 的 tiny reference 路线通过正确性，再逐步增加共享索引、快路、缓存、Dask 和性能优化。

独立运行、定位错误并修复。不要修改独立 reference、样本合同或阈值来满足结果。所有技术选择、未决约束、性能瓶颈、测试实测值及失败都写入 results/。开发完成时提供可执行命令、测试日志、实际 benchmark 表、PIT/fallback/full-incremental 证明及尚未通过的生产门槛，不要用理论加速比冒充实测。首选简单可维护实现；必要时才引入复杂数值证书和专用编译内核。目标是交付可验证的完整闭环，而非堆积工程代码。
