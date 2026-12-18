# LT-001｜LongTable Quant Engine — 完整架构与第一性原理 Building Blocks

> 本地离线转存；内部页面引用已转换为相对路径。强制契约 LT-002 优先；当前实现与验收决策参阅根目录 AGENTS.md 和 acceptance/。

> 本篇保留对话中完整的第一性原理架构设计、示例、公式、模块及 MVP 验收；对话内交互图表转为可复制的静态图示、表格和计算公式。后续用户追加的强制规范见 [LT-002｜强制时间契约：DI shift、alpha_offset、整体 fallback、L1/L2/L3](LT-002_Temporal_Contract.md)，它对本主文中的日期定义、数据缺失、发布和 L1/L2/L3 依赖语义具有优先级。

# 从矩阵计算到 LongTable：金融研究存算一体架构

我认为这个方向值得推进，而且它不仅仅是一次数据存储格式的迁移，而是对整个金融研究计算范式的一次重新设计。

不过，我不建议从 Matrix Computing 直接迁移到完全基于 SQL Join 的 Table Computing。如果这样做，很可能会解决数据灵活性的问题，却丢失过去大量积累的向量化计算优势。

我推荐的目标架构是：

> 以 LongTable 作为唯一的数据组织与交换契约，以有序 Columnar Block 作为计算载体，以 Stateful Operator 作为计算原语，以 Dask 作为分布式调度引擎。

即：存储层不再要求矩阵化，但计算层仍然可以充分利用矩阵化、向量化和连续内存的优势。

# 一、重新定义金融计算范式

传统 Matrix 范式：预先确定时间轴与股票轴，缺失数据占用矩阵位置。

LongTable 范式：仅存储实际存在的观测，支持稀疏覆盖和多频数据。

| Time | ID | Value |
| --- | --- | --- |
| T1 | A | 0.24 |
| T1 | C | 0.38 |
| T2 | A | 0.15 |
| T2 | B | 0.42 |
| T2 | B | 0.46 |
| T5 | C | 0.32 |

```mermaid
flowchart TD
 A["统一物理存储：Daily / Intraday / MBO / Fundamental / Alternative Data"] --> B["按任务动态选择、对齐与分组"]
 B --> C["局部向量化计算：Arrow Array / Segmented Array / Dense Block"]
```

| 维度 | Matrix | 纯 LongTable | 推荐的混合架构 |
| --- | --- | --- | --- |
| 数据覆盖变化 | 较难处理 | 灵活 | 灵活 |
| 多频数据 | 较难支持 | 支持 | 支持 |
| 数据对齐 | 隐式 | 显式 Join | 编译并缓存对齐映射 |
| 向量化计算 | 非常强 | 取决于引擎 | 非常强 |
| 稀疏数据存储 | 利用率低 | 高 | 高 |
| Rolling 计算 | 高效 | 依赖执行方式 | Stateful Kernel |
| 增量更新 | 相对复杂 | 可设计 | 原生支持 |
| 时间分片并行 | 支持 | 支持 | 原生支持 |

这里最重要的设计决定是：**数据的逻辑形态与数据在内存中的计算形态应当解耦。**

# 二、整体系统架构

我会将这套系统划分成六个相对独立的层次。

```mermaid
flowchart TD
 L1["L1 Data Lake: Daily / Intraday / MBO / Seasonal; Daily Parquet · Manifest · Schema"] --> L2["L2 Temporal Data Access: PIT Resolver · Calendar · Instrument Master; Scan · Pruning · Cache"]
 L2 --> L3["L3 Alignment & Block Engine: Anchor Index · As-of Index · Gather Map; Columnar Block · Segmented Array · Dense Block"]
 L3 --> L4["L4 Operator Engine: Map · Rolling · Regression · Cross-section; State · Ring Buffer · Checkpoint"]
 L4 --> L5["L5 Distributed Execution: DAG Compiler · Horizon Analysis · Dask Scheduler; Shard 1 / 2 / 3 / …"]
 L5 --> L6["L6 Research & Production API: Full History / Incremental; Same Operator · Same State Transition · Same Output Contract"]
```

注：图中 L1–L6 是引擎层编号，与 LT-002 中 L1/L2/L3 Alpha 分层是两个不同概念，工程中建议改用 layer_1–layer_6 表达引擎层。

这六层当中，真正需要自主研发的是 L2、L3、L4 及 L5 的计算计划部分。

Parquet、Arrow、Polars 和 Dask 应尽可能作为成熟的基础设施复用，而不是重新实现。

| 组件 | 技术选型 | 职责 |
| --- | --- | --- |
| Storage | Parquet | 持久化、列式压缩 |
| Memory | Arrow-compatible buffers | 内存数据交换 |
| Query Engine | Polars LazyFrame | 扫描、过滤、连接及通用表达式 |
| Alignment Engine | Polars + NumPy | 跨数据源高效对齐 |
| Numerical Kernel | NumPy/SciPy + BLAS（Numba 仅用于经实测有收益的热循环） | 专用金融时序运算 |
| Distributed Engine | Dask Distributed | 任务并发及资源管理 |
| Metadata | SQLite / PostgreSQL | 数据集、依赖和版本管理 |
| State Store | Parquet / Arrow IPC | 持久化算子状态及检查点 |

# 三、Building Block 1：统一的数据模型

## 3.1 不要只定义 Time、Ticker、Value

从逻辑上来说，金融数据可以抽象成：

$$
(\text{time},\text{instrument},\text{value})
$$

但是从工程上来说，这三个字段还不够。尤其是进入 PIT、MBO 和数据修订的场景之后。

我建议定义以下核心语义：

| 字段 | 含义 |
| --- | --- |
| instrument_id | 永久且稳定的证券标识 |
| event_time | 经济事件实际发生或其生效的时间 |
| available_time | 按指定 PIT policy，该信息可以被使用的时间 |
| recorded_time | 数据进入系统或被记录的时间 |
| sequence_id | 同一时间戳下的事件顺序（按适用范围） |
| revision_id | 同一逻辑记录的版本 |
| values... | 一个或多个实际数据字段 |

这里不要求所有数据集物理上拥有全部字段，但必须能够通过数据集契约解释这些语义。

尤其不要直接使用股票代码作为内部主键。换代码、退市、重新上市以及跨交易所重复代码都应该由 Instrument Master 处理。

## 3.2 统一接口，不强求统一物理表形态

我不建议把所有字段强行转换成 EAV 模式：

```txt
time | ticker | field_id | value
```

举个例子，OHLCV 应当存储成：

```txt
time | instrument_id | open | high | low | close | volume
```

而不是拆成五倍数量的记录。

这是因为对于具有相同 coverage、相同时间语义的多个字段，重复存储时间和股票主键并没有价值，还会增加 Join 和解码成本。

建议采用：

**Row-long，Column-wide，即在时间和证券维度上使用 LongTable，在数据属性维度上保留宽表。**

| 数据类型 | 典型逻辑 Key | Value |
| --- | --- | --- |
| Daily Bar | session, instrument | OHLCV |
| Intraday Bar | bar_time, instrument | OHLCV、VWAP |
| MBO | venue, channel, session, sequence | order_id、action、price、size 等 |
| Seasonal | instrument, period, revision | revenue、profit 等 |
| Alpha | decision_time, instrument | alpha_1、alpha_2、… |
| Risk Model | decision_time, instrument | beta、size、value、… |

特别注意：MBO 是一组有序事件，不是 (time, ticker) 上的标量状态，必须保留序列和事件身份。

## 3.3 Daily Parquet 的物理布局

推荐以数据源为单位进行每天的分区，而不是一个交易日所有数据源合并成一个文件。

```txt
lake/
├── market/
│   ├── daily_bar/date=2026-12-17/*.parquet
│   ├── intraday_1m/date=2026-12-17/*.parquet
│   └── mbo/date=2026-12-17/bucket=03/*.parquet
├── fundamental/
│   └── financial_reports/available_date=2026-12-17/*.parquet
├── feature/
│   └── pv_group_01/date=2026-12-17/*.parquet
├── alpha/
│   └── alpha_group_01/date=2026-12-17/*.parquet
└── metadata/
```

分区日期的语义应该明确：

- 行情事件：以事件交易日分区，同时保留可用时间。
- 财报及修订：以发布或知识可用日期组织增量记录。
- Alpha：以输出的 decision date 分区。
- 大体量 MBO：额外按交易所、行情通道或经过验证的 instrument bucket 分片。

这样才不会因为一个三月财报在四月披露，而不得不不断重写三月份的历史文件。

每个数据集还需要一个 Manifest，至少包括：

```yaml
dataset: financial_reports
schema_version: 1
partition_clock: available_time
primary_key:
  - instrument_id
  - report_period
  - revision_id
native_order:
  - instrument_id
  - available_time
  - revision_id
availability_policy: archived_publication
```

另有每个已提交分区的文件列表、版本、行数、时间范围、完整性状态及可用性水位线。

（最新补充：source_file_day 与数据实际时间分离，DI shift back days 作为每个上游源的强制配置，见 LT-002。）

# 四、Building Block 2：PIT Temporal Engine

PIT 不应该被设计成一个在 Alpha 最后阶段执行的 shift 操作，而应该成为数据访问层不可绕过的约束。

## 4.1 双时间语义

假设某份财报：

- 报告期截止：3 月 31 日
- 首次披露：4 月 25 日
- 数据商传送：4 月 26 日
- 修订披露：5 月 10 日

| 3/31 报告期 | 4/25 首次披露 | 4/26 数据可用 | 5/10 修订可用 |
| --- | --- | --- | --- |
| 不可使用 | 不可使用（尚未传送） | 原始版本可用 | 修订版本可用 |

按实际可用时间组织研究视图，而非按报告期组织。

对于任意决策时间 $\tau$，允许进入计算的数据必须满足：

$$
t_{\mathrm{available}}\leq\tau
$$

但 PIT 不止是简单的 backward join。

如果 5 月 10 日修订的是一份更早的历史财报，不能因为它的 available time 更新，就错误地认为它是最新报告期的财报。

因此，针对有修订的数据源需要两步解析：

1. 对每个经济事件或报告期，选择在 $\tau$ 时已可用的最新版本。
2. 再根据经济时间、报告期和具体业务规则选择所需记录。

形式化地定义版本选择：

$$
r^*(e,\tau)=\arg\max_{r\in R_e:\,a_r\leq\tau}(a_r,\mathrm{revision}_r)
$$

其中 e 表示同一个逻辑经济事件，R_e 是它的所有修订版本。

## 4.2 PIT Resolver

建议所有研究代码只能通过类似以下的接口访问研究数据：

```py
data = ctx.read(
    dataset="financial_reports",
    columns=["revenue", "profit"],
    cutoff=decision_time,
    snapshot=snapshot_id,
    pit=True,
)
```

PIT Resolver 负责处理：

- 数据真实可用时间；
- 历史修订版本；
- 数据发布和接收延迟；
- 交易日历及市场时区；
- 股票历史身份；
- 数据快照冻结；
- 停牌、退市等状态。

对于历史数据回补，还需要区分历史可验证的披露时间与我们今天实际下载数据的时间。否则既可能产生未来信息泄漏，也可能错误地让全部历史数据在今天之前不可用。

另外，**PIT 正确性有一个不可突破的边界：如果供应商只保存最终修订后的数据，且没有历史可用时间或旧版本，任何引擎都无法凭空恢复真实的 PIT 数据。**

# 五、Building Block 3：Alignment Engine

这是整个架构中我认为最值得投入研发资源的部分。

传统矩阵能够高效计算，本质上是因为它提前建立了这样一个映射：

$$
(t,i)\longrightarrow \text{memory offset}
$$

所有数据都被迫使用相同的坐标系，所以两个变量相加只需要逐元素相加。

LongTable 并不意味着必须放弃这项优势。我们完全可以在每个计算任务内部，动态建立一个局部的、可复用的坐标系。

## 5.1 Anchor Index：先定义在哪里计算

假设我们现在要计算 Daily Alpha，首先确定输出所在的决策点和股票池：

$$
\mathcal A=\{(\tau,i):i\in U_\tau\}
$$

其中 U_tau 是在该决策时间有效的 PIT Universe。

这个 Anchor 不需要是完整矩形，也不需要依赖任何一个输入数据源的 coverage。

| Anchor Time | ID |
| --- | --- |
| T1 | A |
| T1 | B |
| T2 | A |
| T2 | B |
| T2 | C |

| Source Time | ID | X |
| --- | --- | --- |
| T1 | A | 7 |
| T1 | B | 3 |
| T2 | B | 5 |
| T2 | C | 9 |

按 Instrument 做 backward as-of join：

| Time | ID | Source Row | X |
| --- | --- | --- | --- |
| T1 | A | 0 | 7 |
| T1 | B | 1 | 3 |
| T2 | A | 0 | 7（历史值） |
| T2 | B | 2 | 5 |
| T2 | C | 3 | 9 |

这里假设 X 是可合法向前携带的状态型数据。如果 X 是当日成交量等流量数据，则 T2、A 应该保持缺失，而不是填充 T1 的值。

这里的关键是：研究任务的输出坐标由 Anchor 决定，而不是由输入表的 inner join 决定。

否则，不同的数据 coverage 会悄悄改变最终训练样本及股票池。

## 5.2 将 Join 分解成 Index Mapping 和 Value Gathering

设数据源为 D_j，定义其对齐映射：

$$
\pi_j(k)=\begin{cases}\text{匹配记录的位置},&\text{存在合法记录}\\-1,&\text{不存在合法记录}\end{cases}
$$

那么对齐之后的结果：

$$
\widetilde X_j[k]=X_j[\pi_j(k)]
$$

其中 -1 被解释为 null。

这实际上把昂贵的 Join 拆成了两个步骤：

1. 建立位置映射
2. 根据位置映射批量 Gather

```mermaid
flowchart TD
 A["Price / Volume / VWAP / Spread：多个字段，共用一组时间与股票主键"] --> B["Shared Alignment Map: [0, 1, 0, 2, 3]"]
 B --> C["Aligned Columnar Block：同一 Anchor 上的多个连续列数组"]
```

举个例子，你有：

- 20 个交易日；
- 每天 3,000 只股票；
- 100 个具有相同 Key Coverage 的字段。

一组 int32 Alignment Map 只需要：

$$
20\times3000\times4=240\text{ KB}
$$

如果每个字段都单独生成索引映射，则需要约 24 MB 的索引数据及重复的匹配工作。

所以我会将 Alignment Map Cache 设计为一等公民，而不是在每个 Alpha 中不断重复执行 Join。

缓存身份需要包括：

- Anchor 的版本与顺序；
- Source Key 的版本与顺序；
- PIT policy；
- Join strategy；
- Tolerance；
- 同一时间戳下的匹配规则。

## 5.3 As-of Join 如何做到足够高效？

对于每只股票，将 Anchor 时间和 Source 时间分别排序。

对于已经解析成合法状态更新序列的数据：

$$
\pi_i(\tau)=\max\{j:a_{ij}\leq\tau\}
$$

这是一个典型的 Monotonic Search 问题。

Sorted As-of Merge（原交互图对应的五个步骤）：

| Anchor Time | Source Available Time | 匹配时间 |
| --- | --- | --- |
| 2 | 1,3,7,9 | 1 |
| 4 | 1,3,7,9 | 3 |
| 5 | 1,3,7,9 | 3 |
| 8 | 1,3,7,9 | 7 |
| 10 | 1,3,7,9 | 9 |

只匹配当前时间及之前已可用的记录。由于 Anchor 时间单调递增，Source Pointer 同样只需要向前移动，而不需要为每条记录重新搜索。

对两组已经有序的数据，其匹配复杂度为：

$$
O(N+M)
$$

而逐个 Anchor 进行二分查找则为：

$$
O(N\log M)
$$

但线性 Merge 不一定在所有情形都更快。例如只查询几十个 Anchor，而 Source 是一天上亿条高频记录时，带索引的二分查找可能更划算。

因此底层需要支持三类执行策略：

| 对齐方式 | 适用场景 |
| --- | --- |
| Exact Match | Daily、同频数据 |
| Sorted Merge / As-of | 大批量跨频率时序对齐 |
| Indexed Lookup | 小规模查询、超大规模事件流 |

Polars 原生支持 backward join_asof、分组匹配及 tolerance，可以作为 MVP 的通用实现。不过它要求满足相应的排序条件，涉及 by 分组时，不能完全依赖引擎自动发现错误排序。参考 [Polars join_asof](https://docs.pola.rs/py-polars/html/reference/dataframe/api/polars.DataFrame.join_asof.html)。

我的建议是：**先使用 Polars 实现正确的 Join，再针对热点数据源引入可缓存的 Gather Map，而不是一开始就重写整个 Join Engine。**

## 5.4 不能只读取最近 N 天进行 As-of Join

假设今天需要一份低频财务数据，它的最近有效记录可能出现在 150 天之前。

如果每次都去寻找这份历史记录，I/O 成本会非常高。

所以需要维护 Carry-in State：

```txt
partition_start
    ├── 每只股票在分片开始前的最近合法状态
    └── 本分片之内的全部状态更新事件
```

对于有数据修订语义的源，Carry-in State 可以是每个报告期的有效版本索引，而不只是一个最新 scalar。

从而：

$$
\text{State}_{t+1}=\operatorname{Update}(\text{State}_t,\text{NewEvents})
$$

这让稀疏数据的 As-of Join 从一个反复查找历史的问题，变成一个持续更新状态的问题。

# 六、Building Block 4：内存中的计算布局

LongTable 存储格式不应该直接决定数值计算方式。

我建议同一个计算分片至少支持三种内存布局。

| 布局 | 释义 |
| --- | --- |
| Columnar Block | 所有计算字段以连续的列数组表达，适用于元素运算、过滤、Join 和 Batch 化 Alpha。 |
| Segmented Array | 每只股票的数据在内存中连续排列，以 offsets 定位，支持长度不一致的时序。 |
| Dense Block | 高 coverage 数据临时矩阵化，直接复用 NumPy、BLAS 以及旧矩阵算子。 |

## 6.1 Segmented Array 是值得重点研发的计算原语

例如三只股票的历史数据分别为：

```py
A = [1, 2, 3, 4]
B = [5, 6]
C = [7, 8, 9]
```

可以将它们表达成：

```py
values = [1, 2, 3, 4, 5, 6, 7, 8, 9]
offsets = [0, 4, 6, 9]
```

它本质上类似 CSR 数据结构。

定位第 i 只股票的全部历史数据：

```py
values[offsets[i]:offsets[i + 1]]
```

好处在于：

- 不需要补齐缺失日期；
- 不需要 Python 层逐只股票进行 DataFrame GroupBy；
- 每只股票内部的计算依然是连续内存访问；
- 底层算子用 NumPy/SciPy 批量实现，仅在实测有收益时用 Numba（本项目为纯 Python，不引入 Rust/C++/Cython 扩展）；
- 可以按证券批量、多线程并行。

对于同时涉及横截面计算与时序计算的任务，可以为同一个 Block 维护两组分组索引或 permutation：

| Layout | 主要应用 |
| --- | --- |
| Ticker-major | Rolling、lag、correlation、regression |
| Time-major | Cross-sectional rank、zscore、行业中性化 |

不一定需要持久化两份数据。在分片内通过索引变换或局部重新排列，就能实现两种计算模式。

# 七、Building Block 5：Stateful Rolling Engine

这是第二个最值得重点研发的部分。

金融研究中大量昂贵的 Rolling 运算，本质上不需要重复读取并计算整个窗口，而只是需要维护一组状态变量。

## 7.1 从重复计算转向状态更新

假设要计算过去 W 个观测值的 Rolling Mean：

$$
\mu_t=\frac1W\sum_{j=t-W+1}^{t}x_j
$$

最直接的计算方式，每次都重新计算整个窗口。

但是定义：

$$
S_t=\sum_{j=t-W+1}^{t}x_j
$$

则有：

$$
S_{t+1}=S_t+x_{t+1}-x_{t-W+1}
$$

所以 Rolling Mean 的数学本质是一个支持插入和删除的状态更新系统。

长度为 5 的窗口向前移动一个观测：

```txt
原始 [2, 5, 3, 6, 4]      Sum = 20
移除 2；加入 8
更新 [5, 3, 6, 4, 8]      Sum = 20 - 2 + 8 = 26
```

对于 N 个观测，从朴素窗口重复计算的 O(NW)，下降到 O(N)。

这里并没有发明一种不同于矩阵 Rolling 的新算法，而是将原本隐含在矩阵算子中的高效计算机制，显式地抽象成可增量化、可持久化的状态。

## 7.2 Rolling Statistical State

很多统计量可以通过一组低维的充分统计量或可更新摘要进行计算。

例如 Mean 和 Variance：

$$
n=\sum_j1,\qquad S_1=\sum_jx_j,\qquad S_2=\sum_jx_j^2
$$

$$
\mu=S_1/n,\qquad s^2=(S_2-S_1^2/n)/(n-1)
$$

每个窗口滑动时，仅更新被删除和被加入的数据。

但工程实现中，我不建议直接使用原始平方和作为唯一的方差内核。数据均值很大而方差很小时可能出现严重的数值消减，应使用支持添加和删除的稳定中心矩算法，并在固定边界进行必要的重算校准。

根据算子的数学性质，可以将 Rolling Operator 做如下分类：

| 算子 | 维护状态 | 单次窗口更新复杂度 |
| --- | --- | --- |
| Sum、Mean | Count、Sum | O(1) |
| Variance、Std | Count、Mean、M₂ | O(1) |
| Skew、Kurtosis | 高阶中心矩 | O(1) |
| Min、Max | Monotonic Deque | 均摊 O(1) |
| Covariance、Correlation | 联合中心矩 | O(1) |
| Median、Quantile | 有序窗口结构 | 典型 O(log W) |
| Rolling Regression | Gram Matrix、RHS | O(p²) 更新 |
| EWM | 上一时刻的递推状态 | O(1) |

add/remove 状态复杂度不代表内存也是 O(1)。固定长度窗口通常还需要保存最近的观测，才能知道下一次需要移除什么。

## 7.3 Rolling Regression：复用过去的 Gram 研究资产

这一层与你此前构建的 Rolling Ridge / WLS 体系可以直接打通。

以 Rolling WLS Ridge 为例：

$$
G_t=\sum_{j\in\mathcal W_t}w_jx_jx_j^\top,\qquad b_t=\sum_{j\in\mathcal W_t}w_jx_jy_j
$$

$$
\beta_t=(G_t+\lambda I)^{-1}b_t
$$

窗口滑动时：

$$
G_{t+1}=G_t+w_{\mathrm{new}}x_{\mathrm{new}}x_{\mathrm{new}}^\top-w_{\mathrm{old}}x_{\mathrm{old}}x_{\mathrm{old}}^\top
$$

$$
b_{t+1}=b_t+w_{\mathrm{new}}x_{\mathrm{new}}y_{\mathrm{new}}-w_{\mathrm{old}}x_{\mathrm{old}}y_{\mathrm{old}}
$$

Gₜ + New − Expired → Gₜ₊₁：无需重新计算整个窗口的 Gram。

需要区分两个成本：

- 更新 Gram 的成本是 O(p²)；
- 每次进行一般稠密矩阵分解求解的成本通常是 O(p³)。

对于满足条件的问题，可以进一步使用 Cholesky rank-one update/downdate 等方式维护分解，但必须监控数值稳定性，必要时重新分解。

对于你之前的日频 Panel WLS，甚至可以进一步抽象出 Daily Gram：

$$
G_d=X_d^\top W_d X_d
$$

长周期的 Expanding 或 Rolling Fit 可以直接合并 Daily Gram，而不需要回读所有股票的原始 Feature。

前提仍然是：

- 观测样本及有效掩码冻结；
- 每条观测的权重定义保持一致；
- 特征和 Label 已完成正确的时间对齐；
- Label 只有在成熟后才允许进入训练状态。

这样，你之前的 Gram-based 研究资产并不需要推倒重来，只需要迁移到底层新的 Operator Contract 上。

## 7.4 金融计算中必须明确的三种 Rolling 语义

在 Matrix 时代，一般默认 rolling window 就表示过去 N 个交易日。但在 LongTable 世界，这不再是天然成立的。

假设某只股票的记录如下：

| D1 | D2 | D3 | D4 | D5 | D6 | D7 |
| --- | --- | --- | --- | --- | --- | --- |
| 10 | 20 | 缺失 | 缺失 | 50 | 缺失 | 70 |

| Window | 使用的数据 | 结果 |
| --- | --- | --- |
| 最近 3 个交易日 | D5、D6、D7（D6 缺失） | 60 |
| 最近 3 个有效观测 | D2、D5、D7 | 46.67 |

此示例以跳过缺失值、min_periods=1 为计算规则。

应在算子的契约中显式区分：

```py
rolling_mean(x, window=20, unit="trading_session")
rolling_mean(x, window=20, unit="observation")
rolling_mean(x, window="30m", unit="elapsed_time")
```

另外，还需要确定：

- 窗口左右边界是否闭合；
- 是否包括当前观测；
- min_periods；
- null 与 NaN 的处理；
- 停牌期间是否消耗交易日窗口；
- 是否跨交易 Session；
- 是先 As-of 再 Rolling，还是先在原生观测序列 Rolling 再采样。

最后一项对于 Fundamental 和 Alternative Data 特别重要，因为 forward-fill 之后的统计量，通常并不等于原始稀疏观测的统计量。

Polars 具备按时间和分组定义 rolling window 的接口，可以承接相当一部分通用算子。自研内核应聚焦状态复用、检查点、金融日历和复杂回归等 Polars 单次查询不能直接满足的执行契约。参考 [Polars rolling](https://docs.pola.rs/py-polars/html/reference/dataframe/api/polars.DataFrame.rolling.html)。

# 八、Building Block 6：统一算子协议

我认为这套系统不应只是一个更快的 DataFrame Library，而应该是一个有明确数学契约的 Operator Framework。

可以将所有算子划分为以下类别：

| 算子类别 | 示例 | 执行特征 |
| --- | --- | --- |
| Element-wise | log、add、divide | 无历史依赖 |
| Temporal Alignment | lag、as-of | 依赖索引或前置状态 |
| Bounded Stateful | rolling mean、regression | 有限历史依赖 |
| Recursive Stateful | EWM、部分滤波器 | 递推状态 |
| Cross-sectional | rank、neutralization | 单个时点的完整横截面 |
| Event Stateful | order book reconstruction | 有序事件流与状态机 |
| Global / Batch | expanding fit、PCA | 历史聚合或批量训练 |

每一个算子至少需要声明：

```yaml
operator: rolling_mean
version: 1
input_contract:
  grain: observation
  group_by: instrument_id
  order_by: event_time
window:
  unit: trading_session
  size: 20
  min_periods: 15
  include_current: true
execution:
  partition_axis: time
  lookback: 19
  stateful: true
  mergeable_state: false
  checkpointable: true
output_contract:
  grain: anchor
  dtype: float64
```

状态型算子的内部接口可以类似：

```py
class StatefulOperator:
    def init_state(self, context):
        ...
    def update(self, state, input_block):
        ...
    def emit(self, state, anchor):
        ...
    def checkpoint(self, state):
        ...
    def restore(self, checkpoint):
        ...
```

只有满足数学条件的算子才额外实现 merge、remove 或 compose。并不是所有 Rolling Operator 都可以直接合并状态。

对于无限记忆、不可合并的任意递推算子，也不能假装它支持任意时间分片。

这个原则很重要：**让算子的数学属性决定分布式执行方式，而不是反过来强迫所有算子适应 Dask 的分区模型。**

# 九、Building Block 7：Dask 时间分片并行

我同意你的判断：Dask 应当作为整个系统的并发计算框架。

但我建议 Dask 负责 Task DAG，而不要让 Dask DataFrame 成为统一的计算中间格式。

更适合的组合方式是：

```txt
Dask Distributed
    └── Task
         └── Polars Scan / Lazy Execution
              └── Alignment Engine
                   └── Numerical Operator
                        └── Parquet Output
```

Dask 不需要知道每次加减乘除的细节。一个 Dask Worker 应独立完成有一定计算量的金融研究任务。

## 9.1 时间分片的 Halo 机制

假设你要计算过去 20 个交易日的 Rolling Alpha，可以将整段历史拆分成多个 60 日计算任务。每个任务读取其计算区间之前额外的 19 日数据。

```txt
                 60 days          60 days          60 days
Task 1    [19日Halo][ 输出区间 1 ]
Task 2                     [19日Halo][ 输出区间 2 ]
Task 3                                      [19日Halo][ 输出区间 3 ]
```

每个 Task 都包含：

$$
[\text{Read Start},\text{Compute Start},\text{Compute End}]
$$

前面的额外历史数据被称为 Halo 或 Warm-up Region。

计算完成之后，只输出实际属于当前分片的部分。因此不同任务之间不需要依赖前一个任务完成，能够并行处理整段历史。

## 9.2 时间分片需要考虑 Reading Amplification

设分片长度为 L，最大 lookback 为 H。

在每天数据体量近似相同、没有共享缓存的假设下，历史读取放大率大约为：

$$
A_{\mathrm{IO}}\approx1+\frac HL
$$

原时间分片成本计算器（窗口 W = 20、60、252；分片长度 10–250 日，H=W-1）：

| Rolling Window | Shard 10日 | Shard 60日 | Shard 150日 | Shard 250日 |
| --- | --- | --- | --- | --- |
| 20 日 | 2.90× | 1.32× | 1.13× | 1.08× |
| 60 日 | 6.90× | 1.98× | 1.39× | 1.24× |
| 252 日 | 26.10× | 5.18× | 2.67× | 2.00× |

额外读取量为 H/L×100%。Halo 已超过有效分片长度时，优先考虑状态检查点或更大的分片。

所以分片并不是越小越好。对于 252 日的 Rolling Operator，如果机械地按照每 10 日切一个文件任务，会产生非常严重的重复读取。

## 9.3 DAG 编译器必须做 Horizon Analysis

例如：

```py
x = rolling_mean(close, 20)
y = rolling_std(x, 60)
alpha = delay(y, 5)
```

整个 Alpha 的实际历史依赖不是 60 日，而是：

$$
H=(20-1)+(60-1)+5=83
$$

编译器需要沿着 Operator DAG 递归分析依赖，而不能只看最大的单个窗口。

通用形式为：

$$
H(v)=h(v)+\max_{u\in\operatorname{Parents}(v)}H(u)
$$

这个公式适用于可转换到相同规则时间单位的有限历史依赖。涉及稀疏观测数量、跨频率数据和无限历史递推时，需要使用更完整的 History Requirement，而不是简单的整数。

例如，最近 20 个有效财报观测显然不能通过读取过去 20 个交易日解决。

## 9.4 不同算子应该采用不同的并行策略

| 类型 | 时间并行方法 |
| --- | --- |
| Pointwise | 直接切分 |
| 有限 Rolling | Halo |
| 大窗口 Rolling | Checkpoint + Replay，或较大的 Halo |
| As-of Join | Carry-in State + 本地 Join |
| Expanding Gram | Daily Gram + Prefix Reduction |
| EWM | 顺序状态传递，或适用时使用 Parallel Scan |
| MBO 重建 | Snapshot + Ordered Event Replay |
| Cross-sectional Rank | 每个时点集中全部证券 |
| 全局回归 | 局部统计量 + Reduce / Solve |

举例来说，EWM 可能表示为：

$$
s_t=\beta s_{t-1}+(1-\beta)x_t
$$

一个分片可以将递推关系压缩成仿射变换：

$$
s_{\mathrm{out}}=A_bs_{\mathrm{in}}+B_b
$$

两个分片的组合为：

$$
(A_2,B_2)\circ(A_1,B_1)=(A_2A_1,A_2B_1+B_2)
$$

由于这些仿射变换在精确算术中具有结合性，可以先并行构建分片摘要，再使用 Prefix Scan 获得各分片的初始状态。

不过，并行树状归约会改变浮点运算顺序。如果要求 Bitwise 一致性，就必须固定归约方式，不能随意改变调度引起的计算顺序。

对于 MBO，不能假设所有状态都可以这样合并。例如订单取消依赖于原有订单状态，完整 Order Book 必须由合法快照和后续有序事件重建。行情通道存在 sequence gap 时，也需要显式检测，而不能强行生成结果。

## 9.5 Time × Instrument 混合分片

时间分片应该是主要维度，但不是唯一维度。

|  | S1 | S2 | S3 | S4 |
| --- | --- | --- | --- | --- |
| Bucket 1 | TS Kernel | TS Kernel | TS Kernel | TS Kernel |
| Bucket 2 | TS Kernel | TS Kernel | TS Kernel | TS Kernel |
| Bucket 3 | TS Kernel | TS Kernel | TS Kernel | TS Kernel |
| 横截面合并 | CS Kernel | CS Kernel | CS Kernel | CS Kernel |

TS 阶段可以按证券分桶并行，进入横截面算子时再对同一时间分片进行合并。

Daily 数据通常可以在一个时间分片中放入完整横截面，因此不需要经常进行分布式 Shuffle。

Intraday 和 MBO 的数据量更大，可以在保证事件状态独立性和序列完整性的前提下增加第二个分片维度。

# 十、Building Block 8：Full History 与 Incremental 严格一致

我会把这个约束作为系统的最高级别 Engineering Contract，而不是事后编写一个对比测试去弥补。

## 10.1 不要开发两套计算逻辑

错误的架构是：

```py
if mode == "full":
    compute_vectorized_history()
else:
    compute_incremental_today()
```

两者即便使用了相同公式，仍然可能在窗口边界、缺失值、排序和数值精度上产生差异。

推荐的架构是：

$$
(S_t,Y_t)=F(S_{t-1},X_t)
$$

其中：

- X_t：当前时间点合法输入；
- S_t：当前算子的后继状态；
- Y_t：当前输出；
- F：唯一的计算内核。

```mermaid
flowchart LR
 A["F T1"] --> B["F T2"] --> C["F T3"] --> D["F T4"] --> E["F T5"] --> Y["Y₅ Full"]
 S["Checkpoint S₄"] --> I["F T5"] --> Z["Y₅ Incremental"]
 Y --- Z
```

只要拥有相同的初始状态、相同的输入序列和确定性的状态转换函数，那么可以通过数学归纳法保证其输出序列一致。

Full History 和 Incremental 的区别只应该存在于：

- 处理哪些日期或事件区间；
- 从哪个状态开始；
- 如何分配计算资源；
- 哪些结果已经合法提交。

## 10.2 还需要解决 Bitwise 一致性

数学上相同不代表浮点结果必然完全相同。

例如 (a+b)+c 与 a+(b+c) 在浮点运算中不一定完全相同。

甚至两个拥有相同 Halo 的 Rolling Mean Task，也可能因为状态初始化时间不同，产生微小差异。

因此，如果你的目标是严格的 Full / Incremental 一致性，我建议引入 Canonical Execution Boundary：

1. 逻辑上固定计算块边界，例如每月首个交易日。
2. 有限窗口在这些边界以确定性的顺序重新初始化状态。
3. 完整回算与每日增量，在同一个逻辑块中使用同样的状态更新顺序。
4. 固定排序、精度、null policy、tie-breaking 及并行归约规则。
5. 固定依赖库及数值内核版本。

Dask 的物理 Task 可以包含多个逻辑块，但不能擅自改变逻辑块的数值语义。

对于不能通过有限 Halo 初始化的递推算子，优先采用完全相同的检查点状态链；如果没有检查点，Cold Backfill 就需要从合法的初始状态开始生成。

我会设置两级验收标准：

| 一致性级别 | 要求 |
| --- | --- |
| Semantic Exact | Key、输出覆盖、PIT 来源、缺失位置完全相同 |
| Numerical Exact | 在固定软件和硬件环境下，数值逐位一致 |

通用 BLAS、Polars 多线程归约或浮点模式如果无法保证逐位可复现，就不能声称已经通过 Numerical Exact，需要切换到确定性内核或者作为不符合严格生产契约的研究模式。

也就是说，允许研究阶段追求速度，但进入严格生产体系的算子不能降低一致性的验收标准。

## 10.3 Late Data 与历史修订

这是 Incremental 系统另一个容易出现错误的部分。

需要区分：

- 截至历史决策时点已知的信息；
- 今天才收到的历史信息；
- 今天才发布的历史修订；
- 对错误数据进行的专门修复。

如果一份历史财报今天才修订，它不应改变昨天已经产生的真实 PIT Alpha。

但如果今天的 Alpha 使用最近 4 个报告期的财务信息，那么今天的 Rolling State 可能需要重新纳入被修订的历史报告期。

因此 rolling window 需要区分两种语义：

- As-observed series：使用每个历史决策时点当时已经产生的观测。
- As-of-current series：使用截至当前决策时间可见的历史数据版本。

后者可能需要一个支持历史观测插入、替换或撤回的状态结构，或者对受影响窗口进行局部 Replay。

数据修复则应生成新的数据快照，以及显式的受影响分区清单和重算版本，而不能静默覆盖历史产物。

# 十一、Building Block 9：I/O 优化与缓存机制

相较于 Matrix Storage，LongTable 最大的潜在性能损失，其实未必来自数值计算，而可能来自：

- 反复打开大量 Parquet 文件；
- 重复解码相同的 Key；
- 重复读取同一个时间区间；
- 反复排序；
- 相同数据在多个 Alpha 任务之间重复传递。

因此需要将 I/O 作为独立的一层进行优化。

## 11.1 Scan Fusion：按照数据依赖组织计算任务

假设 100 个 Alpha 都依赖过去 60 天的行情数据。

```txt
低效：
Read -> Alpha 1   Read -> Alpha 2   Read -> Alpha 3   ...
推荐：
Shared Scan -> Shared Aligned Block -> Alpha 1 / Alpha 2 / Alpha 3 / ...
```

每个 Alpha 独立读取、解码和对齐数据；推荐读取一次、对齐一次，在同一个 Block 上批量计算多个 Alpha。

在理想情况下，如果每个交易日只有一个相关源文件，100 个 Alpha 独立读取 60 日数据，需要发起 6,000 次文件读取；融合之后则只有 60 次源文件读取。

这不是实际速度提升的测量结果，但很好地说明了为什么 Task Fusion 比单纯增加 Worker 数量更重要。

Polars 的 scan_parquet 支持 Lazy Scan、列投影和谓词下推，也可利用 Parquet 统计信息跳过不必要的数据读取。应该优先采用这些能力，而不是先读取全部字段再过滤。参考 [Polars scan_parquet](https://docs.pola.rs/api/python/stable/reference/api/polars.scan_parquet.html)。

## 11.2 多级缓存

| Cache | 缓存内容 | 消除的重复成本 |
| --- | --- | --- |
| Metadata Cache | File Manifest、Partition 信息 | 文件发现、目录遍历 |
| Data Block Cache | 已解码的列式数据 | Parquet I/O、解压 |
| Alignment Cache | Gather Map、Row Mapping | Join、索引构建 |
| Operator Cache | 公共中间计算结果 | 重复计算 |
| State Cache | Checkpoint、Ring Buffer | 历史回放 |

你之前提到的 Ring Buffer 很适合这里，但要区分两种不同的 Buffer：

- Data Ring Buffer：复用最近 N 日原始数据。
- Operator Ring Buffer：维护各 Rolling Operator 的历史观测和状态。

前者是性能缓存，可以驱逐；后者是计算状态，需要能够准确恢复。

## 11.3 I/O 成本模型

可以将单个 Task 的成本近似表示为：

$$
\begin{aligned}
T_{\mathrm{task}}={}&T_{\mathrm{schedule}}+T_{\mathrm{open}}\\
&+T_{\mathrm{read}}+T_{\mathrm{decode}}\\
&+T_{\mathrm{align}}+T_{\mathrm{compute}}\\
&+T_{\mathrm{write}}+T_{\mathrm{transfer}}
\end{aligned}
$$

真正的性能优化不应该只看 T_compute，而应该在每个 Task 中对上述成本进行分项统计。

尤其是 Parquet 文件过小时，每日文件打开和元数据读取可能成为主要成本。可以保留每日 Parquet 作为权威数据源，同时按需构建可丢弃、可重建的连续日期 Read Pack，降低反复读取小文件的固定开销。

# 十二、Building Block 10：DAG Compiler 与 Dask Runtime

研究员编写的 Alpha 依赖关系，可以被自动编译为真正的执行计划。

```mermaid
flowchart TD
    A[Daily Bar] --> C[Shared Scan]
    B[Fundamental] --> D[PIT Resolver]
    C --> E[Alignment Block]
    D --> E
    E --> F[Rolling 20D]
    E --> G[Rolling 60D]
    E --> H[Fundamental Ratio]
    F --> I[Alpha A]
    G --> I
    F --> J[Alpha B]
    H --> J
    I --> K[Batch Output]
    J --> K
```

DAG Compiler 的主要职责为：

1. 收集所有 Alpha 依赖的数据源和字段。
2. 自动推导输入历史范围。
3. 合并相同的数据读取。
4. 合并相同的 Alignment Map。
5. 识别公共计算子表达式。
6. 根据算子性质选择 Halo、Checkpoint 或 Reduce。
7. 根据数据量和内存预算进行物理任务分片。
8. 将物理任务提交给 Dask。

例如上图 Rolling 20D 同时被 Alpha A、Alpha B 使用，但只应该计算一次。

## Dask 的具体使用方式

```py
from dask import delayed
from dask.distributed import Client

client = Client(...)

tasks = [
    delayed(execute_shard)(
        shard=shard,
        plan=compiled_plan,
        snapshot=snapshot_id,
    )
    for shard in shards
]

futures = client.compute(tasks)
results = client.gather(futures)
```

每个 execute_shard() 内部已经完成批量 I/O、Alignment、Rolling 和 Alpha 计算，最终主要返回输出分区的位置、状态和诊断信息，而不是把巨大的 DataFrame 传回 Scheduler。

Dask 官方文档也明确指出细粒度 Task 具有调度开销，应当避免构建过多的小任务。参考 [Dask Delayed Best Practices](https://docs.dask.org/en/latest/delayed-best-practices.html)。

还有一个需要特别注意的事情：Polars 本身已经是多线程计算引擎。

如果 Dask 同时启动 16 个 Worker，而每个 Worker 中的 Polars 又启动 16 个计算线程，就会产生 CPU oversubscription。

因此初期应当采用：

- 少量 Worker Process；
- 明确限制每个 Worker 的 Polars、BLAS 线程数；
- 每个 Worker 在本地完成较大粒度的连续计算任务；
- 尽量保证数据本地性，避免 Worker 之间传输大型 Block。

基于 Profiling 再决定是否需要更细粒度的并行。

# 十三、研究员所使用的 API

最终我希望这个系统对研究员来说，操作复杂度并不会明显高于现在的 Matrix Framework。

以下是我设想的 Research API，属于接口设计示例，并不是目前已实现的代码。

```py
@alpha(
    name="pv_momentum_group",
    requires=[
        "daily_bar.close",
        "daily_bar.volume",
        "fundamental.profit",
    ],
    outputs=[
        "alpha_momentum",
        "alpha_volume",
        "alpha_profit",
    ],
    frequency="daily",
)
def calculate(ctx):

    close = ctx.read("daily_bar.close")
    volume = ctx.read("daily_bar.volume")

    profit = ctx.asof(
        "fundamental.profit",
        policy="latest_available",
    )

    momentum = close / ts.delay(close, 20) - 1

    vol_ratio = volume / ts.mean(
        volume,
        window=20,
        unit="trading_session",
    )

    return ctx.emit(
        alpha_momentum=cs.rank(momentum),
        alpha_volume=cs.rank(vol_ratio),
        alpha_profit=cs.rank(profit),
    )
```

研究员不需要手动管理：

- 文件路径；
- 数据分片；
- PIT Join；
- Ticker Alignment；
- Halo 区间；
- Ring Buffer；
- Dask Task；
- Incremental State。

输出仍然是一张可以一次性完成 I/O 的 LongTable：

```txt
date, instrument_id,
alpha_momentum, alpha_volume, alpha_profit
```

这也兼容我们此前讨论的 Alpha-as-Data 设计：一个研究任务可以声明多个输出，其他 Alpha 又可以依赖其中任何一个输出。

Full History 和 Incremental 只是调用参数的不同：

```py
engine.run(
    alpha="pv_momentum_group",
    start="2016-01-01",
    end="2026-12-17",
    mode="full",
)
```

```py
engine.run(
    alpha="pv_momentum_group",
    date="2026-12-17",
    mode="incremental",
)
```

底层 DAG、算子契约和输出格式保持不变。

### 发布与生产机制

一次成功的增量更新应当完成以下事务：

```mermaid
flowchart TD
    A[检查上游数据完整性] --> B[冻结输入版本]
    B --> C[Load Checkpoint]
    C --> D[执行 Alpha DAG]
    D --> E[写入临时输出及状态]
    E --> F{校验通过?}
    F -->|是| G[提交 Manifest]
    F -->|否| H[保留原版本并记录失败]
    G --> I[下游可见]
```

输出与对应的新 Checkpoint 应在同一逻辑提交中发布，避免出现输出已经更新，但状态仍停留在昨天的情况。

重跑同一个输入版本和交易日应该满足幂等性。

# 十四、建议的工程模块划分

```txt
quant_engine/
│
├── catalog/
│   ├── dataset_registry
│   ├── manifest
│   └── snapshot
├── temporal/
│   ├── pit_resolver
│   ├── calendar
│   └── instrument_master
├── storage/
│   ├── parquet_scan
│   ├── block_cache
│   └── parquet_writer
├── alignment/
│   ├── anchor_index
│   ├── asof_join
│   ├── gather_map
│   └── alignment_cache
├── block/
│   ├── columnar_block
│   ├── segmented_array
│   └── dense_block
├── operators/
│   ├── elementwise
│   ├── timeseries
│   ├── cross_sectional
│   ├── regression
│   └── event_state
├── state/
│   ├── ring_buffer
│   ├── checkpoint
│   └── state_store
├── planner/
│   ├── dependency_dag
│   ├── horizon_analysis
│   ├── task_fusion
│   └── partition_planner
├── runtime/
│   ├── dask_executor
│   ├── incremental
│   ├── backfill
│   └── commit
└── diagnostics/
    ├── profiler
    ├── pit_validator
    └── parity_checker
```

这不是要求第一版就编写这么多模块，而是先定义清楚组件边界，避免 I/O、状态、Alpha 逻辑和并发方式混在一起。

# 十五、MVP 应该如何推进

我不建议第一版就尝试兼容从 Daily 到 MBO 的所有数据。这样会使体系过早复杂化，也很难判断 LongTable 本身究竟有多少性能损失。

## Phase 1：证明正确性和基本性能

Daily + Seasonal MVP（优先开发）

- Daily Parquet 存储
- Anchor Index
- Exact / As-of Join
- PIT Resolver 与历史版本
- Rolling Mean / Std / Correlation
- Cross-sectional Rank
- Dask 时间分片与 Halo
- Full / Incremental 一致性测试

## Phase 2：降低相对于 Matrix 的计算成本

- Shared Alignment Map。
- Segmented Array。
- Stateful Rolling Kernel。
- Data Ring Buffer。
- Checkpoint 与历史重放。
- DAG Fusion 与批量 Alpha 输出。
- Legacy Matrix Operator Adapter。

## Phase 3：扩展至高容量、混合频率场景

- Intraday 多 Session。
- Time × Instrument 混合并发。
- 历史状态 Snapshot。
- MBO Event Replay。
- 跨频率对齐。
- Late Event 与 Revision-aware Rolling。

# 十六、性能实验和验收标准

在正式开发之前，我认为应该进行一次 LongTable vs Matrix Benchmark Lab。先弄清楚性能差距到底来自哪里。

建议对比五组实现：

| 实现 | 目的 |
| --- | --- |
| A：现有 Matrix + NumPy | 性能基线 |
| B：原生 Polars LongTable | 测量纯表计算成本 |
| C：Polars + Shared Alignment | 测量索引复用价值 |
| D：Segmented Array + Stateful Kernel | 测量专用算子价值 |
| E：D + Dask | 测量分布式并行收益 |

实验规模可以按你现有日频研究场景设置：

- 10 年历史；
- 每日约 3,000 只股票；
- 100–500 个 Feature；
- 不同数据源具有不同 Coverage；
- Rolling Window 为 20、60、252 日；
- 同时测试 Daily 和稀疏 Seasonal Data；
- 测试 1、4、8、16 Worker。

Coverage 必须作为一个自变量进行实验，而不是仅测试完整数据。

| Coverage 实验分组 | 覆盖率 |
| --- | --- |
| 接近稠密 | 99% |
| 轻度缺失 | 80% |
| 中度稀疏 | 50% |
| 高度稀疏 | 10% |

示意实验参数，非实测性能结果。

记录以下指标：

| 指标 | 研究目的 |
| --- | --- |
| Wall-clock time | 最终研究效率 |
| CPU time | 实际计算成本 |
| File opens / bytes read | I/O 放大及固定成本 |
| Peak RSS | 节点内存压力 |
| Alignment time | Key 对齐成本 |
| Rolling kernel time | 算子性能差距 |
| Cache hit rate | 数据复用效率 |
| Dask speedup | 并发扩展能力 |
| Incremental latency | 每日生产效率 |
| Exact parity rate | 生产可靠性 |

正确性实验还需要覆盖：

- IPO、退市、停牌及股票代码变更；
- 跨交易日和分片边界；
- 同时间戳多事件；
- 数据延迟、修订和乱序；
- 不同 Rolling 缺失值语义；
- Worker 失败、重复运行和 Checkpoint 恢复；
- 不同合法物理分片下的数值一致性。

性能收益必须在这些正确性约束全部满足后，再与传统 Matrix 系统进行公平对比。

# 十七、我对这套架构的核心判断

从第一性原理出发，我认为整个框架最有价值的技术抽象可以压缩成六个 Building Blocks。

| Building Block | 职责 |
| --- | --- |
| Temporal Record | 表达金融信息在什么时间发生、又在什么时间可用。 |
| Anchor Index | 定义研究结果应该在哪些坐标上产生。 |
| Gather Map | 将跨数据源 Join 转化为可复用的位置索引。 |
| Compute Block | 将灵活的存储布局转化为高效的连续内存布局。 |
| Stateful Operator | 将反复读取历史和重复计算转化为状态更新。 |
| Execution Planner | 依据算子的数学性质组织数据依赖、并发和增量执行。 |

其中，Alignment Engine 和 Stateful Operator Engine 是我最建议你自主研发的两个核心组件。Dask 和 Polars 则尽量作为成熟、可替换的基础设施。

我甚至不认为 LongTable 的计算成本必然高于矩阵。对于 coverage 接近 100%、时间轴固定、可以直接向量化的计算，原始矩阵当然具有明显优势；但是如果数据高度稀疏、需要反复跨频对齐，或者存在大量可以复用的计算状态，LongTable 混合架构有可能在全链路成本上取得优势。

本方案中，Row-long/Column-wide、局部矩阵化、以 Dask Task 为调度单位，以及严格的 Numerical Exact 生产契约，是我根据你的约束主动选择的设计。尚未进行实际 Benchmark，也不能预先保证性能收益。

最终目标不是废弃矩阵，而是让矩阵从一种强制的存储范式，退回到一种可以按需选择的计算范式。这样既解除历史研究框架在时间、Coverage 和数据粒度上的限制，又能够最大程度保留已有研究资产。

# 本地 MVP 的新增执行顺序（用户补充后）

根据 LT-002，先建立 Daily Parquet + 时间契约 + L1/L2/L3 DAG，再以 Barra Residualization（LT-TC01）和 Rolling WLS Ridge（LT-TC02）两个测试案例完成端到端闭环。两个案例均只需要合成数据，无需内部行情、风险模型或生产仓库。先通过 PIT、fallback、mask、模型成熟、全量增量及重启契约；随后才优化和实测，不把理论加速倍数当成实测或 SLA。

## 本地开发入口

- [LT-002｜强制时间契约：DI shift、alpha_offset、整体 fallback、L1/L2/L3](LT-002_Temporal_Contract.md)：先完成基础日期、PIT、整体 fallback 及 Alpha 分层测试。
- [LT-TC01｜Barra Residualization — Weighted SVD、NaN Mask、Shared Alignment 与 Benchmark](LT-TC01_Barra_Residualization.md)：验证共享对齐、预分解、Mask 分组、Batch Kernel、Dask。
- [LT-TC02｜Rolling WLS Ridge — L2/L3 Alpha Combine、每日 Gram、FIFO、fit/infer 与 Benchmark](LT-TC02_Rolling_WLS_Ridge.md)：验证日级 Gram、窗口状态、季度重拟合、L2/L3 与 fit/infer。

两个测试均为待本地开发，先用 tiny/dev mocks，通过正确性门控，再扩大规模。
