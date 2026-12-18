# LongTable Quant Engine · Development Kit

**版本** 2026-12-17 v0.1 ｜**用途** 交给本地开发 Agent（目标模型：GPT-6.3 Astra）｜**范围** 合成数据、日频 MVP、Barra Residualization 与 Rolling WLS Ridge。

这是独立的离线开发规格包，不是已经实现或经过实盘验收的交易/研究引擎。不依赖 Notion 页面、旧对话或真实市场数据；所有当前四篇笔记正文、旧数学契约和案例均已封装。原交互视觉在 Notion 中已静态化；本包保留公式、Markdown 表格、Mermaid 和代码。引用源 ID 位于 references/source_manifest.json，只作溯源。

## 交给本地 Agent

解压后，在目标 GPT-6.3 Astra（由宿主手动选定模型）中打开本目录，直接给它 [START_ASTRA.md](START_ASTRA.md) 中的任务。它应读取 [AGENTS.md](AGENTS.md) 和 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)，无需读 Notion。

## 入口

| 文件 | 作用 |
|---|---|
| [docs/ARCHITECTURE_LAYERS.md](docs/ARCHITECTURE_LAYERS.md) | 引擎四层依赖、模型扩展接口与 AST 守卫 |
| docs/LT-001_Architecture.md | 完整 17 节架构及 10 个 Building Blocks |
| docs/LT-002_Temporal_Contract.md | 强制 DI shift / alpha_offset / 整体 fallback / L1 L2 L3 |
| docs/LT-TC01_Barra_Residualization.md | Weighted SVD、NaN mask、补集 Gram、Shared Map、Batch GEMM |
| docs/LT-TC02_Rolling_WLS_Ridge.md | 日级 J、FIFO、季度 fit/infer、成熟边界及 benchmark |
| references/ | 既有 Rolling Ridge 设计全文和 WLS Solver 离线实施契约 |
| config/lab.json | 规模、种子、故障场景、数值预算、测试配置 |
| config/datasets.json | 默认额外 shift、源日历、available_time、路径与键（种子生成器使用；引擎改读 config/families） |
| docs/LT-003_Data_Access_Engine.md | Data Family、共享 Alignment、Coverage/Fill Policy 与 Ring Buffer（优先级高于其余文档） |
| config/families/ | 每个 Data Family 一个 JSON（di_index、ii_index、di_shift_back_days 及可选成员） |
| alphas/ | 每个 Alpha 一个 .py（Alpha 子类）+ 一个 .json 元数据；示例 example_union_sum |
| mock/tc03.py | TC03 mock Data Families（不同列名、lag、dtype、universe、修订与故障） |
| mock/generate.py | 可执行 deterministic synthetic Parquet 生成工具 |
| reference/oracles.py | 可运行独立数值参考（不是优化内核） |
| checks/ | 种子模块及小型数学 smoke tests |
| acceptance/ | 完整矩阵、性能阈值、结果表样板与验收规则 |

## 起步

Python 3.11+ 建议独立 venv。依赖库不是随包 vendored；安装之前请按本地开发政策处理环境。

```bash
python -m venv .venv
# activation 按系统执行
python -m pip install -r requirements-dev.txt
python -m unittest discover -s checks -v
python mock/generate.py --case barra --profile tiny --dry-run
python mock/generate.py --case ridge --profile tiny --dry-run
python mock/generate.py --case barra --profile tiny --out data/barra_tiny
python mock/generate.py --case ridge --profile tiny --out data/ridge_tiny
```

`--dry-run` 不需要 Polars、不写数据；正常生成需要 Polars。输出必须写进一个**尚不存在的或空的**目录（引擎仅允许重建带有 `.quant_engine_owned` 标记的自建目录，拒绝清空或覆盖非空的外部用户路径），防止覆盖版本。小样本通过后 `--profile dev`，需要时 `--profile realistic`；`full_scale` 或大体量必须先记录可用磁盘/内存。Ridge mock 产生 Raw L1 上游输入、标签与权重，**不预先生产 L1/L2**；本地 Agent 必须通过真实时间 resolver 生成 L1，再进入 Ridge。Barra mock 对 Raw Alpha 使用相同日期契约。数据路径与字段详见 mock/README.md。

## 引擎 CLI（已实现，quant_engine/）

所有用户操作走同一个入口，参数全部来自 YAML（`configs/<case>/<profile>.yaml`，加载时校验；YAML 原文写入每次运行记录）。完整说明见 [quant_engine/README.md](quant_engine/README.md)，结果见 [results/REPORT.md](results/REPORT.md)。

仓库只提交代码、配置、测试、文档与 mock/reference 生成器（公开仓库）。`results/` 只跟踪 Markdown 报告（REPORT.md、DECISIONS.md）；CSV/JSON/日志证据、夹具与存储由 `python -m quant_engine acceptance -c configs/acceptance/<profile>.yaml` 在本地重建，关键数字写入 REPORT.md。

```bash
python -m quant_engine mock -c configs/mock/tiny.yaml                      # mock/generate.py 夹具
python -m quant_engine pipeline -c configs/pipeline/tiny.yaml              # Barra + Ridge L1→L2→L3 组合链
python -m quant_engine daily -c configs/pipeline/tiny.yaml --date 2020-01-10   # 单日增量更新
python -m quant_engine backfill -c configs/pipeline/tiny.yaml              # Dask 日期分片回填
python -m quant_engine benchmark -c configs/benchmark/tiny.yaml            # 单日更新延迟与分阶段开销
python -m quant_engine multivalue run -c configs/multivalue/tiny.yaml      # TC04 多值分析师 EPS（分段块）
python -m quant_engine multivalue latency -c configs/multivalue/tiny.yaml  # TC04 单日增量延迟（分阶段）
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml          # acceptance/test_matrix.csv 全部必选项 + results/ 交付物
```

验收门禁分为两级并分别报告：
- **研究级容差门禁（research gate）**：语义/key/mask 精确且满足各案例数值容差（Barra 1e-8，Ridge 1e-9 等），由 `acceptance`、`benchmark`（`parity_ok`）、`sweep`（`parity_all`）和 `barra evaluate` 统一检查并在未通过时返回非零退出码（exit 1）；必选项数量从 `acceptance/test_matrix.csv` 动态推导，不写死。
- **严格生产发布门禁（strict release gate）**：要求同路径逐位一致（`bitwise_ok`）、跨机/多线程证明（O2）以及已设定的 `max_fallback_depth`（D1）；当前标记为 `NOT_APPROVED`，不以研究级容差代替严格发布批准。

可选故障场景：
```bash
python mock/generate.py --case barra --profile tiny --scenario timing --out data/barra_timing
python mock/generate.py --case ridge --profile dev --scenario timing --out data/ridge_timing
python mock/generate.py --case barra --profile tiny --scenario invalid --out data/barra_invalid
```

其他极端用例由 acceptance/test_matrix.csv 与文档的 mock recipes 约束，扩展时不要修改参考 oracle。

## 性能纪律

旧历史设计的季度 expanding warm merge <0.5s、Ridge solve <50ms 是待验证目标；Barra 默认乘积计数（95%、20 masks）与 19.57 倍 Ridge 历史 raw Gram 减少量都是理论，不代表本机端到端耗时。每个场景须分开 I/O/align/Gram/solve/infer/verify/write，记录真实 P50/P95、RSS、错误率及完整环境。

## 本包不包括

- 生产源接入、真实 Barra exposure、交易数据、生产账户/凭证。
- 已完成的 LongTable Engine 或 Dask 性能结论。
- 对用户本机的模型选择或自动启动开发任务。

由本地 Agent 实现，运行 correctness → benchmark → report。详见 [验收标准](acceptance/ACCEPTANCE.md)。

原始设计文档里的代码段及历史 CLI 名称属于实现草案；本包当前可执行命令以上述 README 为准。开发阶段与完成条件以 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) 为准。实际交付包验证记录见 [QA_REPORT.md](QA_REPORT.md)。
