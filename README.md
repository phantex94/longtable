# LongTable Quant Engine

基于纯 Python 的日频长表量化研究引擎（`quant_engine/`）：`Daily Parquet → PIT / Alignment → Fast Kernel → Dask → Parquet`。

技术栈：Python 3.11+、NumPy、SciPy、Polars、Dask、pyarrow、PyYAML 与 Loguru（详见 [requirements-dev.txt](requirements-dev.txt)）。

> **当前验证与发布边界**
> - **研究级容差门禁（research gate）**：当前仅基于**合成数据**通过全部必选项（必选项数量从 [acceptance/test_matrix.csv](acceptance/test_matrix.csv) 动态推导，当前 61/61），最新实测结果与测量环境见 [results/REPORT.md](results/REPORT.md)。
> - **严格生产发布门禁（strict release gate）**：状态为 **`NOT_APPROVED`**。同路径逐位一致（`bitwise_ok`）与研究级容差（`parity_ok`）分开报告；仍受跨机/多线程证明（O2）与 `max_fallback_depth` 未设值（D1）约束，不以研究级容差代替实盘/严格发布批准。

## GitHub Wiki 指南入口

完整中文使用、研发与研究指南发布于 [LongTable 中文 Wiki](https://github.com/phantex94/longtable/wiki)：

| 角色 / 入口 | 页面 | 内容 |
|---|---|---|
| **User** | [User Quickstart](https://github.com/phantex94/longtable/wiki/User-Quickstart) | 端到端调用场景（`pipeline` / `daily` / `backfill` 与 `run.mode`） |
| **User** | [User YAML Configs](https://github.com/phantex94/longtable/wiki/User-YAML-Configs) | 25 份 YAML 配置逐份说明与字段手册 |
| **User** | [User CLI Operations Map](https://github.com/phantex94/longtable/wiki/User-CLI-Operations-Map) | 13 个一级命令、24 条调用路径双向反查地图 |
| **User** | [User Operations and Troubleshooting](https://github.com/phantex94/longtable/wiki/User-Operations-and-Troubleshooting) | 单案例调用、排查、验收与常见问题 |
| **Researcher** | [Researcher Alpha Guide](https://github.com/phantex94/longtable/wiki/Researcher-Alpha-Guide) | 编写单输出、多输出与多值 Alpha |
| **Researcher** | [Researcher Check and Panel](https://github.com/phantex94/longtable/wiki/Researcher-Check-and-Panel) | `alpha check`、`open_context` 与 `[T, N, C]` 矩阵投影 |
| **Researcher** | [Researcher Dask Scheduling](https://github.com/phantex94/longtable/wiki/Researcher-Dask-Scheduling) | Dask 并行拓扑、halo 放大、单进程拐点与内存调度 |
| **Researcher** | [Researcher Ridge Gram](https://github.com/phantex94/longtable/wiki/Researcher-Ridge-Gram) | Ridge 增广 Gram 矩阵推导与算例 |
| **Researcher** | [Researcher TC-B1-B6 Benchmarks](https://github.com/phantex94/longtable/wiki/Researcher-TC-B1-B6-Benchmarks) | TC-B1..B6 基准设计与同口径前后实测 |
| **Developer** | [Developer Architecture](https://github.com/phantex94/longtable/wiki/Developer-Architecture) | 四层包依赖边界、核心概念与数据流 |
| **Developer** | [Developer Call Chains](https://github.com/phantex94/longtable/wiki/Developer-Call-Chains) | 核心命令从 CLI 到函数的调用链与签名 |
| **Developer** | [Developer Extending and Testing](https://github.com/phantex94/longtable/wiki/Developer-Extending-and-Testing) | 模型扩展接口、AST 分层守卫与测试方式 |
| **Reference** | [CLI and API Reference](https://github.com/phantex94/longtable/wiki/CLI-and-API-Reference) | CLI、YAML 配置与 Python-only API 对照 |
| **Maintenance** | [Wiki Checks and Maintenance](https://github.com/phantex94/longtable/wiki/Wiki-Checks-and-Maintenance) | Wiki 检查与维护说明 |

## 已实现能力与四层架构

引擎已实现于 [quant_engine/](quant_engine/README.md)，按 [docs/ARCHITECTURE_LAYERS.md](docs/ARCHITECTURE_LAYERS.md) 分为四层（包层依赖由 `tests/test_architecture_layers.py` AST 守卫强制检查；日内 Alpha 数据流 `L1 → L2 → L3` 与包层相互独立）：

| Layer | 模块 | 核心能力 |
|---|---|---|
| **0 · Backbone** | `api`、`access`、`alignment`、`catalog`、`owned`、`planner`、`profiling`、`projection`、`records`、`runtime`、`segmented`、`storage`、`temporal`、`utils` | LT-002 PIT 三重门禁与整体 `FALLBACK`、LT-003 Data Family / 共享读取与 `ctx`、`open_context`、`project_panel`、M4 multi-output / `xs_*` / 计算侧 `±inf → NaN` 诊断、Loguru `FALLBACK` 告警与 `fallback.jsonl` 审计日志 |
| **1 · Lifecycle** | `lifecycle` | 训练样本选择、成熟边界检查、季度/定期 refit、候选模型、`pin` 发布与推理隔离 |
| **2 · Operators** | [operators/barra](quant_engine/operators/barra/README.md)、[operators/multivalue](quant_engine/operators/multivalue/README.md) | LT-TC01 Barra Residualization（`B0..B4`、Weighted SVD、补集 Gram、多精度兜底）、TC04 多值分析师 EPS（`SegmentedBlock` 与聚合算子）；严禁跨 sibling 或反向导入 `lifecycle` |
| **2 · Models** | [models/ridge](quant_engine/models/ridge/README.md) | LT-TC02 Rolling/Expanding WLS Ridge（无截距 sum-loss、日级 `J_t`、FIFO 增量与规范归约、季度 fit/infer） |
| **3 · Assembly & Eval** | `__main__`、`acceptance`、`benchmark`、`book`、`chain`、`cli`、`config`、`eval`、`evidence`、`registry`、`report`、`scale` | 统一 15 命令 CLI、YAML 严格校验、组合链、Alpha Book、区域 Alpha 注册与生产编排、基准/扫描与验收报告汇总 |

对外稳定 Python 入口见 [quant_engine/api.py](quant_engine/api.py) 与 [alphas/README.md](alphas/README.md)。

## Agent 与开发者快速入口

协作 Agent 与新读者在阅读大文件前，建议优先通过以下入口定位上下文与规则：

- [AGENTS.md](AGENTS.md)：仓库架构、CLI、不变量、并行红线与状态词表索引。
- [CLAUDE.md](CLAUDE.md)：跨 harness 导入入口（引用 `@AGENTS.md`）。
- [.agents/skills/longtable-ops/SKILL.md](.agents/skills/longtable-ops/SKILL.md)：统一操作路由技能（按场景只加载 1–2 个子手册）。
- 只读 `guide` 子命令（无需 `-c` 配置文件，输出 JSON）：

```bash
python -m quant_engine guide commands
python -m quant_engine guide configs
python -m quant_engine guide regions
python -m quant_engine guide layers
python -m quant_engine guide sizing --tickers 5000 --days 300 --backdays 120 --alphas 1 --kernel-ms 80 --ram-gb 32
```

[`configs/regions/`](configs/regions/) 提供 JP（63 个因子）、TW（61 个）和 CN（47 个）的示例。每个市场绑定一个交易时钟和一个 Barra 模型，因子名用于演示。可在 `alpha check` 的 YAML 顶层设置 `region: JP`，让同一份 Alpha 模板在指定市场运行。每个 Engine 只运行一个市场，输出隔离在 `store/<region>/alpha/`。合成示例默认使用 `DEFAULT` 和原有的 `store/alpha/`。参见 [区域绑定与检查](quant_engine/README.md#regional-binding)。

## 安装与最小起步

建议使用 Python 3.11+ 独立虚拟环境。`requirements-dev.txt` 包含运行时与测试依赖（含 `loguru>=0.7,<0.9`）：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
```

> **隔离运行与目录保护提示**
> - `mock`、`pipeline`、`daily`、`backfill`、`alpha check` 等命令默认写入 `data/`（已被 gitignore，可重建）。
> - `acceptance`、`benchmark`、`sweep`、`barra evaluate`、`multivalue latency` 等命令会写入 `results/`（其中 `acceptance` 会更新已跟踪的 `results/REPORT.md`）。建议在仓库隔离副本或单独指定的输出目录中试跑，避免覆盖原有报告。
> - 引擎仅允许重建包含 `.quant_engine_owned` 标记的自建目录，拒绝清空或覆盖非空的外部目录。

### 1. 只读索引与零副作用 YAML 校验

```bash
python -m quant_engine guide commands
python -m quant_engine pipeline -c configs/pipeline/tiny.yaml --dry-run
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml --dry-run
```

### 2. 运行 tiny 合成示例

```bash
python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml
python -m quant_engine mock -c configs/mock/tiny.yaml
python -m quant_engine pipeline -c configs/pipeline/tiny.yaml
python -m quant_engine daily -c configs/pipeline/tiny.yaml --date 2020-01-10
python -m quant_engine backfill -c configs/pipeline/tiny.yaml --start 2020-01-02 --end 2020-01-09
```

- `--dry-run` 仅校验 YAML 配置与参数，不写入数据。
- 退出码：`0` 通过，`1` 运行或校验/门禁失败，`2` 配置非法或拒绝执行（错误会指出文件名与字段路径）。
- YAML 作业在工作目录的 `runs/` 下写出运行记录 JSON（含 `argv`、YAML 原文与摘要）。`guide` 只读，`alpha submit`、`alpha promote` 和 `registry sync` 直接使用命令行参数。

### 3. 种子模块检查与独立合成数据生成

若只需检查底层种子数学工具或单独生成合成夹具：

```bash
python -m pytest -q tests/core/test_mock_generator.py tests/barra/test_barra_kernel.py tests/ridge/test_ridge_math.py
python mock/generate.py --case barra --profile tiny --dry-run
python mock/generate.py --case ridge --profile tiny --dry-run
python mock/generate.py --case barra --profile tiny --out data/barra_tiny
python mock/generate.py --case ridge --profile tiny --out data/ridge_tiny
```

`mock/generate.py --dry-run` 不依赖 Polars 且不写盘；正常生成需要 Polars。Ridge mock 只产生上游 Raw L1 输入、标签与权重，不预先生产 L1/L2。可选故障场景：

```bash
python mock/generate.py --case barra --profile tiny --scenario timing --out data/barra_timing
python mock/generate.py --case ridge --profile dev --scenario timing --out data/ridge_timing
python mock/generate.py --case barra --profile tiny --scenario invalid --out data/barra_invalid
```

## 从区域工作区到生产

每个市场使用一个独立的 Git 仓库。框架提供可运行的 [JP 示例](examples/mock_backend_JP/) 以及 TW、CN 的空白模板，无需 Git 子模块。下列命令在仓库根目录生成 JP 基础数据，检查已批准版本，回填四个交易日，再更新最后一天。

```bash
python -m quant_engine mock dataset -c configs/mock/dataset_tiny.yaml
python -m quant_engine prod plan -c configs/prod/tiny_jp.yaml
python -m quant_engine prod backfill -c configs/prod/tiny_jp.yaml --start 2023-02-13 --end 2023-02-16
python -m quant_engine prod daily -c configs/prod/tiny_jp.yaml --date 2023-02-17
python -m quant_engine guide dictionary --registry examples/registry_index.json --tag economic_driver=short_interest
```

示例生成 15 条 `FRESH` 回执。L1 产出两列，L2 只扫描 `pressure` 及其键和标记，L3 对残差做截面标准化。在 `data/prod/tiny_jp/prod_state.json` 查看版本、字段依赖和按经济驱动因素分组的覆盖情况。输出与账本保存在 `data/prod/tiny_jp/store/JP/alpha/`。

新版本通过 `alpha submit` 提交，可用 `--dataset` 触发自动检查。`alpha promote` 按 `staged → approved → deprecated` 更新状态。只加载可信代码，校验时也会执行 Python。详见[提交、同步与影子运行](examples/README.md)。

## 统一 CLI（15 个命令）

任务参数由 `configs/<case>/<profile>.yaml` 提供（加载时严格校验）。[区域工作区示例](alphas/README.md) 展示如何用 `mock dataset` 生成只读基础数据，再通过 `--dataset` 和 `--alpha-dir` 对外部 `alphas/JP/` 执行 `alpha check` 与 `alpha run`。完整注册表见 [quant_engine/registry.py](quant_engine/registry.py)，详细行为见 [quant_engine/README.md](quant_engine/README.md)。

| 命令 | 示例 | 作用 |
|---|---|---|
| `guide` | `python -m quant_engine guide commands` | 只读 JSON 索引（`commands` / `configs` / `regions` / `specs` / `dictionary` / `layers` / `sizing`） |
| `alpha` | `python -m quant_engine alpha check -c configs/alpha/check_tiny.yaml` | 检查 PIT、等价性与字段，运行工作区 Alpha，提交或更新版本状态 |
| `registry` | `python -m quant_engine registry sync --backend examples/mock_backend_JP examples/mock_backend_TW examples/mock_backend_CN --registry examples/registry_index.json` | 同步跨区域 Alpha、字段和标签索引 |
| `prod` | `python -m quant_engine prod plan -c configs/prod/tiny_jp.yaml` | 校验生产清单并冻结版本，同一清单支持 `prod daily` 与 `prod backfill` |
| `mock` | `python -m quant_engine mock -c configs/mock/tiny.yaml` | 批量生成配置列出的 `mock/generate.py` 合成夹具 |
| `barra` | `python -m quant_engine barra residualize -c configs/barra/tiny.yaml` | Barra 残差化；同配置也支持 `barra dump` 与 `barra evaluate`（写 `out_dir`） |
| `ridge` | `python -m quant_engine ridge fit -c configs/ridge/tiny.yaml` | Ridge 拟合；同配置也支持 `ridge infer` 与 `ridge run` |
| `pipeline` | `python -m quant_engine pipeline -c configs/pipeline/tiny.yaml` | Barra + Ridge `L1 → L2 → L3` 组合链（全量/增量/分片） |
| `daily` | `python -m quant_engine daily -c configs/pipeline/tiny.yaml --date 2020-01-10` | 单日增量更新（单进程 `shared_day`） |
| `backfill` | `python -m quant_engine backfill -c configs/pipeline/tiny.yaml --start 2020-01-02 --end 2020-01-09` | 日期范围回填，默认 `topology=contiguous`（`P` 个连续日期区间） |
| `benchmark` | `python -m quant_engine benchmark -c configs/benchmark/tiny.yaml` | 单日更新延迟、Dask 扩展与回填基准（写 `results/s4/`） |
| `sweep` | `python -m quant_engine sweep -c configs/sweep/tiny.yaml` | Ridge `K` 扫描：单进程与 Dask threads/processes 对比（写 `results/ridge_sweep/`） |
| `acceptance` | `python -m quant_engine acceptance -c configs/acceptance/tiny.yaml` | 运行 `acceptance/test_matrix.csv` 全部必选项并生成 `results/` 交付物 |
| `access` | `python -m quant_engine access workload -c configs/access/workload_tiny.yaml` | 滚动窗口/多输出/Alpha 并行基准（TC-B1..B6）；另有 `access grid`（A13 网格） |
| `multivalue` | `python -m quant_engine multivalue run -c configs/multivalue/tiny.yaml` | TC04 多值分析师 EPS；支持 `prepare`、`run`、`daily` 与 `latency` |

常用子命令完整字面量：

```bash
python -m quant_engine barra dump -c configs/barra/tiny.yaml
python -m quant_engine barra evaluate -c configs/barra/tiny.yaml
python -m quant_engine ridge infer -c configs/ridge/tiny.yaml
python -m quant_engine ridge run -c configs/ridge/tiny.yaml
python -m quant_engine access grid -c configs/access/grid_smoke.yaml
python -m quant_engine multivalue prepare -c configs/multivalue/tiny.yaml
python -m quant_engine multivalue daily -c configs/multivalue/tiny.yaml --date 2021-01-04
python -m quant_engine multivalue latency -c configs/multivalue/tiny.yaml
```

## 可观测性、状态词表与 FALLBACK 审计

每条输出按 [docs/LT-002_Temporal_Contract.md](docs/LT-002_Temporal_Contract.md) 记录状态枚举：

| 状态 | 含义 |
|---|---|
| `FRESH` | 由当前 `use_day` 合法输入计算（允许 0 行已提交空快照） |
| `FALLBACK` | 必需分区缺失/晚到/未提交，或 `model_not_ready`；整体结转上一合法交易日并保留溯源 |
| `UNAVAILABLE` | 不存在合法前驱日 |
| `QUARANTINED` | 输入非法（重复键、原始分区 `±inf`、算子拒绝） |
| `EXCLUDED` | 训练样本日不可用（标签未成熟或特征降级） |

`FALLBACK` 实时告警与审计日志行为：

- 运行 `python -m quant_engine guide dictionary --store data/pipeline/tiny/store/alpha --tag data_source_type=price_volume` 可按标签查找输出组和字段。去掉 `--tag` 可查看全部列定义、日期范围和字段血缘。标签取值见 [tags.yaml](configs/taxonomy/tags.yaml)，修改标签后重放已提交的日期即可更新索引，无需重算。
- 运行 `python -m quant_engine guide specs --store data/pipeline/tiny/store/alpha` 可只读查看静态合约。备份时将 `specs.jsonl`、`receipts.jsonl`、`alpha_dictionary.json` 与对应的 Parquet 文件一起保留。通过 `OutputStore` 读取时会自动还原窗口、父级来源和旧版内嵌合约。不同的 Barra L2 分解模式可共存，读取时用 `decomp_mode` 指定模式。
- 每次**新提交**的整组 `FALLBACK` 会在提交进程 `stderr` 通过 Loguru 输出一条 `WARNING`，并在对应输出存储的 `receipts.jsonl` 同级追加一条 UTF-8 记录到 `fallback.jsonl`（包含 `output_group`、`requested_di`、`snapshot`、`commit_seq`、`trigger`、`resolved_di`、`origin_data_day`、`source_file_days`、`model_ref` 等字段）。
- 重跑复用已提交的 `FALLBACK` 输出时，只汇总输出一次 `FALLBACK reuse count=N`，**不重复追加** `fallback.jsonl`。
- 规划阶段与普通 `sparse_event` 稀疏结转保持静默；CLI `stdout` 仍保持纯净 JSON。
- 仅 `receipts.jsonl` 决定数据可见性；审计日志写入失败只向 `stderr` 报错，复用不会补写缺失事件。详细查询命令见 [quant_engine/README.md](quant_engine/README.md)。

## 两级验收门禁与性能边界

- **研究级容差门禁（research gate）**：语义、键与 mask 精确匹配且满足各案例容差（如 Barra `1e-8`、Ridge `1e-9`），由 `acceptance`、`benchmark`（`parity_ok`）、`sweep`（`parity_all`）与 `barra evaluate` 统一检查，失败时返回退出码 `1`。
- **严格生产发布门禁（strict release gate）**：要求同路径逐位一致（`bitwise_ok`）、跨机/多线程证明（O2）以及已设定的 `max_fallback_depth`（D1），当前保持 `NOT_APPROVED`。
- **性能与测试纪律**：历史设计中的季度 expanding warm merge `<0.5s`、Ridge solve `<50ms`、95% 覆盖率/20 masks 等指标属于理论假设而非通用保证；本机与 Linux 环境的真实分阶段耗时、RSS 与吞吐记录见 [results/REPORT.md](results/REPORT.md)。并行运行须固定 `tasks == P`、`processes=True`、`threads=1`（`OMP`/`OPENBLAS`/`MKL`/`POLARS_MAX_THREADS=1`），并在任务结束后调用 `release_engine`。

日常开发用快速测试，提交前运行全套测试。全套测试包含多进程回放、端到端验收和大型工作负载。

```bash
python -m pytest -q -m "not slow"  # 快速测试
python -m pytest -q                 # 全套测试
python -m pytest -q tests/test_docs_cli.py tests/test_cli.py tests/test_agent_ops.py
```

## 仓库目录与规范优先级

| 路径 | 作用 |
|---|---|
| [docs/LT-003_Data_Access_Engine.md](docs/LT-003_Data_Access_Engine.md) | Data Family、共享 Alignment、`ctx` 与 Ring Buffer 契约（最高优先级） |
| [docs/LT-002_Temporal_Contract.md](docs/LT-002_Temporal_Contract.md) | 强制时间契约、PIT 三重门禁、整体 `FALLBACK` 与 `L1 → L2 → L3` |
| [docs/ARCHITECTURE_LAYERS.md](docs/ARCHITECTURE_LAYERS.md) | 四层包边界、模型扩展契约与 AST 守卫 |
| [docs/LT-001_Architecture.md](docs/LT-001_Architecture.md)、[docs/LT-TC01_Barra_Residualization.md](docs/LT-TC01_Barra_Residualization.md)、[docs/LT-TC02_Rolling_WLS_Ridge.md](docs/LT-TC02_Rolling_WLS_Ridge.md) | 总体架构与 Barra / Ridge 案例规格 |
| [quant_engine/access/README.md](quant_engine/access/README.md)、[quant_engine/operators/barra/README.md](quant_engine/operators/barra/README.md)、[quant_engine/operators/multivalue/README.md](quant_engine/operators/multivalue/README.md)、[quant_engine/models/ridge/README.md](quant_engine/models/ridge/README.md) | 各子系统说明 |
| [alphas/README.md](alphas/README.md)、[configs/](configs/)、[configs/families/](configs/families/)、[configs/lab.json](configs/lab.json) | Alpha 示例、YAML 配置、Data Family 定义与实验参数 |
| [mock/](mock/README.md)、[reference/oracles.py](reference/oracles.py)、[tests/](tests/) | 合成数据生成器、独立数值参考、种子检查与测试套件 |
| [acceptance/ACCEPTANCE.md](acceptance/ACCEPTANCE.md)、[acceptance/test_matrix.csv](acceptance/test_matrix.csv)、[results/REPORT.md](results/REPORT.md)、[results/DECISIONS.md](results/DECISIONS.md) | 验收规范、必选矩阵与已跟踪的 Markdown 报告 |

**文档冲突优先级**：`LT-003` > `LT-002` > `ARCHITECTURE_LAYERS` / `acceptance/ACCEPTANCE` / `configs/lab.json` > `LT-001` / `LT-TC01` / `LT-TC02` > `docs/archive/references/`。

> **历史追溯材料**：[docs/archive/references/](docs/archive/references/) 仅保留作为早期数学合同的离线追溯记录；当前可执行接口与行为一律以 `quant_engine/` 代码、本 `README.md` 与 `guide` 输出为准。

## 不包括的范围

- 生产数据源接入、真实 Barra exposure、交易数据与生产账户/凭证。
- 未经正式门禁关闭的实盘或严格生产发布批准（`NOT_APPROVED`）。
- 对用户本机模型的选择或自动启动外部开发任务。
