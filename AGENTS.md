# LongTable Quant Engine — 本地开发 Agent 执行契约

## 目标与工作方式
本仓库是 **开发交付包而非已实现的引擎**。目标是交付可重复验证的 Daily Parquet → PIT/Alignment → Fast Kernel → Dask → Parquet 的最小闭环，必须实现两个案例：LT-TC01 Barra Residualization，LT-TC02 Rolling / Expanding WLS Ridge（L1→L2→L3）。

用户希望由 GPT-6.3 Astra 完成本地开发。若宿主允许选择模型，请由用户/宿主选择该模型；不要假装已经切换模型，也不要尝试猜测 CLI 的模型 ID。无需访问 Notion、内部行情、生产环境或互联网研究文档。安装依赖属于本地环境前置操作，不得为解决 mock 实验读取真实行情、凭证或私有仓库。

## 仅读本地文件（优先级）
0. [LT-003 Data Access Engine](docs/LT-003_Data_Access_Engine.md)（frank 2026-12-18：优先级高于下列全部 DevKit 文档；它未改变的部分仍以 1–4 为准）。所有 Alpha 经 Data Family 注册表与 ctx.read / ctx.align / ctx.emit 读取数据，不自行拼路径或 join。
1. 本文件和 [强制时间契约](docs/LT-002_Temporal_Contract.md)。源 shift 采用“额外回拨”，如迁移已有绝对 shift 必须显式转换；mock 一律使用额外回拨。
2. [开发执行规范](IMPLEMENTATION_PLAN.md)、[验收标准](acceptance/ACCEPTANCE.md)、[机器可读配置](config/lab.json)。
3. [完整架构](docs/LT-001_Architecture.md)、[Barra](docs/LT-TC01_Barra_Residualization.md)、[Rolling Ridge](docs/LT-TC02_Rolling_WLS_Ridge.md)。
4. references/ 中的旧数学契约只作离线参考；旧示例、计时与本项目的状态/时间规范冲突时以 1–3 为准。

## 不可改变的业务契约
- 以 use_day=DI 输出。alpha_offset 永久默认 1；对每个 raw source：file_day=prev_td(prev_td(DI,1),di_shift_back_days_s)。交易日历、available_time 和 committed manifest 是独立的三重约束，不能通过文件存在或文件名代替 PIT。
- L1 只消费固定上游 Parquet；L2 消费同一 use_day 的已完成 L1（fit 单独声明 label、weight 等训练输入）；L3 消费 L2。禁止对已 shift 的 L1/L2 再应用 alpha_offset；显式 lag 除外。
- required source 最新应存在分区缺失、未完整提交、截止前不可用时，整条 Alpha/多输出组回退前一合法交易日；保留 requested_di 与 resolved_di、fallback 原因、depth、原 model_id/输入版本。已有前日 fallback 继续传播，不能伪造 fresh；没有合法前值返回 unavailable。禁止逐源临时混日期、静默零填、无历史快照偷用最新修订。数值失败 quarantine；真正稀疏且不计划更新的 state source 按声明的 carry-in，不误判缺分区。
- 默认下游 required parent degraded 时整条下游也 fallback。训练期间 fallback 观测默认排除并记录明确 excluded 状态，不能重复计入被携带的原始日；故障导致的未成熟/缺失不等同已合法空贡献。不要擅自改语义以追求速度。
- Barra：每列 Alpha 独立 mask；原风险全集先做合法截面与正权重筛选；共享 Q、sqrt(w) 和实算 G0=QᵀQ，按 basis/version/axis/mask/policy 绑定；Q_I 的投影须修正，不把 Q_I 视为单位正交基。不得直接用病态 Gram 伪逆掩盖数值秩。快路通过验证再发布，不确定则稳定直接 SVD 或高精度/quarantine。
- Ridge：共同有效行（所有固定有序特征+label+weight），每日 J_t=Z_tᵀW_tZ_t，Z=[X,1,y]；sum-loss 且无截距、lambda 仅求解时加一次；5d label、历史 data_day clock gap=6、512日 warmup、季度 refit；rolling L 独立配置。实际 label availability 必须校验。日贡献、模型、pin 不可变；infer 不读取 label/训练权重/Gram，也不触发拟合。model pin 实际生效后才可用。
- Full vs incremental 共享 kernel；同一冻结输入/逻辑分块、日期序与版本，输出 key、mask、fallback provenance 与日期集合必须精确一致。浮点容差和严格 bitwise 两级分别报告，不将 allclose 当 bitwise。正式生产模式要求规范计算路径；若无法证明逐位一致，只能声明通过研究级数值等价、不批准严格发布。
- 不得生成假 Benchmark 数字，理论成本不是实测。任何失败、fallback、quarantine 均计入报告。性能目标不得高于正确性。原始数据与已提交版本保留；缓存可重建。

## 开发循环（最少代码、先闭环）
先读本仓库全部四篇文档的必要章节，运行现有 seed smoke。按 IMPLEMENTATION_PLAN 分阶段；每次实现一个可执行的最小工作流，跑测试、保存实际命令和结果、修复失败后再扩展。自行 Profiling 和选择安全内核，不能为覆盖用例写硬编码结果或大量阻碍自主开发的脚手架。将未决业务决策、假设和缺陷记入 results/DECISIONS.md，不要静默替用户决定有业务影响的变更。

## 实现约束（frank，2026-12-17）
- 纯 Python：NumPy / SciPy / Polars / Dask / pyarrow（配置用 PyYAML）；不引入 Rust、C/C++ 或 Cython 扩展；Numba 仅用于经实测有收益的热循环。
- 每个用户操作走同一个 CLI（`python -m quant_engine <command> -c <yaml>`，见 quant_engine/README.md），所有参数来自 YAML（`configs/<case>/*.yaml`，加载时校验并给出明确错误，YAML 原文写入每次运行记录）；管线以接受单个配置对象的普通函数暴露，不写死参数。
- 文档与代码同一提交更新；设计文档改动保留业务契约，原因记入 docs/CHANGELOG.md，不改阈值或 reference。

## 完成条件
- 通过 acceptance/test_matrix.csv 全部 mandatory 项，报告分开的 semantic、tolerance numerical、bitwise status（如 production strict 未通过不能标为验收）。
- 实现 Tiny→Dev→Realistic 渐进基准；硬件不足时明示停留规模和原因，full 2520 日仅在合适硬件/磁盘预算下运行，不猜测。
- 正确性 reference 独立于优化求解器；提供原始 WLS / Ridge 对照、实际时序与输入快照追踪。
- 输出结果：results/correctness.csv、results/timings.csv、results/run_manifest.json（环境、CPU、线程、版本、随机种子、命令、规模、快/冷缓存、失败和 fallback）、results/REPORT.md。
- 不要修改种子数据、独立 reference 与验收阈值来使测试通过；变更规范需留变更记录及重新运行报告。
