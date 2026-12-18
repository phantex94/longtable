# 本地开发执行计划（不依赖 Notion）

## 成功定义

2 条真实读取 synthetic Parquet 的管线实现共享对齐、PIT、整组 fallback、批量数值内核，先用单机参考，再用 Dask 物理日期分片。交付可执行代码、测试、Benchmark、实际输出与恢复结果。不要把种子生成器的 smoke test 当作引擎验收。

## 0. 先处理可能冲突的约定

| 风险 | 决策 |
|---|---|
| 引擎层 L1–L6 与 Alpha L1–L3 同名 | 前者命名 layer_1…layer_6，后者 alpha_level |
| DI shift 是否重复 | mock 按 additional shift，alpha_offset=1；Raw file_day=prev_td(DI,1+shift)，不能在消费 L1/L2 时再 shift |
| latest 源缺失 | whole-alpha carry，预先 resolve fallback target；所有多输出组共同状态；稀疏预期无更新不是缺失 |
| fallback 与时间并行 | freshness preflight 后生成 deterministic per-day plan；fresh tasks 独立；fallback task 依赖上一合法产物或已经提交的回执；史算不偷看未来修订 |
| Label maturity 与 DI | old data_day clock：c=prev_td(DI,1)，e=prev_td(c,6)。必须检查 label available_time 与实际拟合截止。Tiny 为显式短期测试系列 |
| Q rank 与 raw SX rank | 业务参考为已存 Q_I，raw exposure reference 单独对照；近阈值秩差异不得静默解决 |
| 数学一致性与 bitwise | 报告两级，不能用容差冒充逐位；最终规范归约/批量路径，超预算 quarantine |
| H/Z 零置换 | 仅 RHS scratch buffer，输出缺失掩码恢复，G_I 排除无效样本 |
| Rolling empty vs missing | empty 合法日贡献零且记录日历位置；未到/缺失分区不当零；训练 fallback 排除并注明 |
| 旧笔记的 model effective data day | 新输出是 use_day；模型生效 pin 的 use_day 独立于候选 fit 完成 |

## 1. Stage S0：离线 seed preflight

- 创建独立环境、保存 Python/NumPy/Polars/BLAS/Dask 版本及实际 CPU/RAM/磁盘。
- unittest seed smoke；真实 Parquet tiny fixture 生成/roundtrip；验证 schema、manifest、calendar、faults。这里尚未验证引擎。
- 明确范围：不读取任何 CSV/Parquet 以外的真实用户文件，不导入 Notion。
- 冒烟样本对出错时首先修正 generator/消费约定；不可篡改 expected hand-calculated reference。

## 2. Stage S1：时间契约与 I/O MVP

建议模块：`quant_engine/catalog.py, temporal.py, storage.py, alignment.py, planner.py, runtime.py`，以简单 Python 类型、可测试函数和不可变文件 refs 起步。
- Dataset registry 从 config/datasets.json 加载；calendar 从 fixture registry 读取。resolve DI→data_day→physical file_day，再核对 manifest 的 committed、available_time、revision、完整性、预期更新与 snapshot。使用 source fixture 的已知时间不是运行时系统时钟。
- 读取多源同日分区一次，采用 Polars lazy scan，按需列投影。排序 ID、重复键拒绝；为源/coverage group 构建一次 exact map，-1 为不存在，不能拿 -1 在 NumPy 中取最后一条。
- 在 date-block 开始前 resolve 完整必需窗口（包含真实 lookback + carry-in），避免把不同源各自寻找替代日。
- 定义输入/输出 manifest，先 staging 写，校验后单写者提交；不能将未登记文件视为已提交。output 的 value/NaN/status/manifest provenance 分离。
- 实现 whole-output fallback resolver 及同日 L1/L2/L3 DAG；pending/failed 单元不得被下游 fresh 读取。
- T-01…T-14 全部通过才进入优化（真正未实现的测试保持 NOT_RUN，不能 mark pass）。

### 接口预期（可根据工程情况改名，但保留职责）
```python
plan = resolve_day(di, alpha_spec, source_manifest, calendar, snapshot)
# plan includes required source file days, legal revisions, diag/fallback ref
block = load_aligned_day(plan, feature_spec)
result = run_operator(block, numerical_policy)
receipt = validate_and_commit(result, plan, output_group)
```
在 fresh 之外，fallback 根据先前已提交合法 receipt 构造 carry，不执行新鲜计算；历史 backfill 可以按原 cutoff 重建同一 receipt。

## 3. Stage S2：Barra baseline → optimized

- 按 LT-TC01 raw risk axis 固定 ID + positive weights；Weighted Basis prepare 一次；用实际 G0 检查完整截面正交性；保存全套 basis identity。
- B0 independent raw oracle + stored-Q_I SVD。输入错位/非法权重/inf 拒绝，empty/zero explicit。
- B1 每列 mask direct Gram + verified stable solve（在良态时），不无条件 Cholesky。
- B2 按精确 packed bytes + length 对 mask group；同组多 RHS，factor LRU 与 basis identity 绑定。
- B3 Dense GEMM，临时 zero scratch rhs；稳健 direct-first，只有通过证书/误差门槛可用 complement，边界 SVD 或高精度/隔离。对照独立 Q_I SVD 和 raw WLS；rank threshold 非等价单独记录。
- B4 Dask 按日期块执行 B3，保证文件打开和 common basis prepare 不乘 Alpha 数；只传小引用，Worker 不将巨型 Block 返回 Scheduler。
- B01…B12 全部验收；记录 mask 组数、route、fallback 数与阶段计时。
- 实现说明（LTQE-2，2026-12-17）：代码在 `quant_engine/barra/`（见其 README），仅用 Python + NumPy/SciPy/Polars/Dask/pyarrow/mpmath（无 Rust/C/Cython 扩展；Numba 仅在实测有效时用于热循环）；所有运行参数来自 YAML（`configs/barra/tiny.yaml`、`dev.yaml`，`load_config` 校验）；验收入口 `python -m quant_engine.acceptance --profile tiny|dev --case barra`。变更记录见 docs/CHANGELOG.md。

## 4. Stage S3：Ridge baseline → optimized

- 从生成的 raw parquet 真实构建 L1，按 L1 use_day=next_td(sample_data_day) 与 label/weight sample_data_day 对齐。fit 日期使用真实成熟 label；8:30 cutoff、c=prev(DI,1)、标准 gap=6 与旧 512/季度 refit。Tiny 单独命名并缩短。
- Daily J_t: float64 (K+2)^2，n_used、样本集合与 source version；weighted augmented design。
- Reference 独立重新读冻结原始 X/y/w，用 augmented least squares，不借缓存 Gram。必要时尺度与近阈值高精度诊断。
- Store J → FIFO enter/leave → canonical month/day reduction → solve(G+lambda*I,h) → candidate checkpoint+coef → actual pin。每个贡献仅加入一次；一天明确 excluded 不改变日历窗；缺失必需日不得装成零。
- Infer 只加载合法 pinned coef + same-use_day L1，不读取 label/w/Gram、不另 shift。L3 合成仅消费当日合法 L2。默认整组 degraded 传播。
- Full / daily Incremental / restart / random shard 用同一个 fit/infer kernel 和一致版本。验证归约和位级状态；研究 tolerances 不是 strict bitwise 批准。
- R01…R14 全部验收；测 warm/cold 和全窗原始 baseline。Dask 并行 prepare 日贡，不在每个日期重复全窗。
- 实现（LTQE-3）：`quant_engine/ridge/`，参数来自 `configs/ridge/{tiny,dev}.yaml`（`load_config` 校验），验收 `python -m quant_engine.acceptance --case ridge --profile tiny|dev`，证据 `results/ridge/<profile>/`；临时业务选择见 results/DECISIONS.md R1–R16。

## 4b. LT-003 Data Access Engine（LTQE-6，优先级高于本计划其余部分）
- 实现说明（LTQE-6，2026-12-18）：代码在 `quant_engine/access/`（见其 README）；Data Family 为 `config/families/**.json`，Alpha 为 `alphas/<name>.py + .json`；Barra 与 Ridge 已改经 `ctx.read` / `ctx.align` 读取，输出与改动前逐位一致（`results/access/case_parity.json`）。验收入口 `python -m quant_engine.acceptance --case access --profile tiny`，TC03 A01–A13 与 LT-003 §5 手算例见 acceptance/test_matrix.csv 的 Access 行。变更记录见 docs/CHANGELOG.md。

## 5. Stage S4：组合与性能

- 完整 L1→L2→L3 + Barra，复用同一 IO/时间 planner；制造缺分区/修订/完整空快照/late label，检查产物与模型 provenance。
- Tiny 核心工作流通过之后逐步 dev、realistic；每层实际测内存、时间、raw file opens、physical bytes read、alignment 和数值核。
- 线程控制在启动 worker/导入底层库前完成，例如 POLARS_MAX_THREADS、OPENBLAS_NUM_THREADS、MKL_NUM_THREADS，记录真实 threadpool.info。不得多个无限线程池竞争。
- 先独立测试单 worker，后 4/8/16（不足硬件则记录实际 P）。20–60 日期块只是候选配置，不是承诺最佳。
- 运行 acceptance 中所有门槛，保存报告及回归测试；任何速度提升必须用同输入、同精度、同输出契约的配对测量比较。
- 实现（LTQE-4）：同一 CLI `python -m quant_engine <command> -c <yaml>`（`quant_engine/cli.py`，见 quant_engine/README.md）；组合链 `quant_engine/chain.py`（Barra 多组 + Ridge L1→L2→L3 共用一个 planner/Engine/store），分阶段计时 `profiling.Stopwatch`，单日增量更新延迟与 Dask 扩展 `quant_engine/benchmark.py`（`configs/benchmark/<profile>.yaml`），验收 `python -m quant_engine acceptance -c configs/acceptance/<profile>.yaml` 写出 results/{correctness.csv,timings.csv,run_manifest.json,REPORT.md}；决策见 results/DECISIONS.md S1–S16。

## 推荐阶段性回执

| 阶段 | 可交付证据 |
|---|---|
| S0 | seed tests、Parquet fixture roundtrip、profile run manifest |
| S1 | T 测试结果、source plan 与 fallback receipt 样例、full/incremental key parity |
| S2 | B 测试结果、independent reference误差、mask group/factor reuse |
| S3 | R 测试结果、FIFO/日贡 identity、模型 pin 与 predict parity |
| S4 | timing CSV、hardware/env、失败与稳健路线报告、完整复现命令 |

实现代码应尽可能少而聚焦。未验证的性能优化不要成为生产默认；不足的数据结构/求解器能力可以先使用简单安全基线，明确待优化项。
