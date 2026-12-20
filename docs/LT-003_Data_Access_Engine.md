# LT-003｜Data Access Engine — Data Family、共享 Alignment、Coverage/Fill Policy 与 Ring Buffer

> 版本 v0.2 · 2026-12-17 · 状态：已实施（`quant_engine/access/`） · 类别：Architecture。本文件是数据访问与 `ctx` 的最高优先级契约，与仓库内其他规格冲突时以本文件为准；实现与用法见 [quant_engine/access/README.md](../quant_engine/access/README.md)。

> 本页记录 2026-12-17 对 LongTable Quant Engine 的新增约束与设计修订。它是四篇既有文档的独立补充，不替换原始架构、PIT 合同及两个 Test Case。用户约束为强制要求；算法、接口和物理执行建议已在 `quant_engine/access/` 实施。TC03 验收项（A01..A13、LT003-S5）列于 [acceptance/test_matrix.csv](../acceptance/test_matrix.csv)，当前仅在合成数据上通过研究级门禁。

## 1. 修订背景与用户确认的约束

现有 LongTable 存储方案面对 1,000 个或更多 Alpha 时存在两类重复成本：不同研究员随机选择数据组合，Coverage 不同，逐 Alpha 执行 Merge/As-of Join；时间指针只移动一个交易日，但各 Alpha 仍反复读取过去 60 日甚至更长窗口的 Parquet。

用户新增的现实约束：

- 所有 L1 Alpha 的直接上游依赖都是数据，由统一元数据管理器 Data Family 管理，不是其他 Alpha。L2/L3 则按原有 DAG 语义消费上游 Alpha；拟合的 label 和 weight 仍按各自数据合同读取。
- 每个 Data Family 已具有 di_shift_back_days、di_index（时间轴对应的 Parquet 列名）、ii_index（Ticker 对应的 Parquet 列名）。Framework 应自行识别这两个键，不要求研究员手写 Join 或硬编码原始字段名。
- Alpha 可能请求一整段时间窗口，金融数据对齐需要同时覆盖 Days/Time 和 Tickers 两个维度。
- 每个 DI 的 L1 Alpha 是无中间状态依赖的独立计算：由 PIT 合法的窗口输入决定，产出当天 Parquet。Ring Buffer 是可丢弃、可重建的性能缓存，不是 Alpha 正确性所依赖的状态。
- 数据对齐不应强制取 Intersection。用户可以选择并集（这里按用户所说 mutual part 的补充语境解释为 Union/full outer coverage）、交集、左右基准或 Anchor，并自行选择缺失值处理方式，例如让各源在并集的缺失区域分别填零。
- 批量 Alpha 的数据读取应支持 Lazy Scan、列投影、谓词下推及共享缓存，不能把所有源全部加载进内存，更不能放任每个 Alpha 独立读文件、对齐与填充。

本页提炼的核心原则：LongTable 统一存储与时间语义，局部 Anchor 统一计算坐标；任何 Coverage 和 Fill Policy 不应迫使底层重新做 Key Matching。缓存丢失影响速度，不影响输出。

## 2. Data Family：统一数据访问协议

| 已存在的成员 | 定义 | 处理 |
| --- | --- | --- |
| di_index | 数据时间轴所在 Parquet 列名 | 映射为统一逻辑时间键 |
| ii_index | Ticker/Instrument 所在 Parquet 列名 | 转为稳定 instrument_id，不能按股票字符串的位置硬拼 |
| di_shift_back_days | 相对基础日期继续回拨的交易日数 | 由 Temporal Resolver 统一解析 |

示例（列名仅为示意，不假设真实线上 Schema）：

```yaml
market:
  di_index: trade_date
  ii_index: ticker
  di_shift_back_days: 0
fundamental:
  di_index: report_date
  ii_index: security_id
  di_shift_back_days: 1
barra:
  di_index: date
  ii_index: instrument
  di_shift_back_days: 1
```

建议通过既有 Registry 或薄适配层扩展 grain、calendar、data type、alignment policy、expected update、availability/version policy、instrument mapping、tie-breaker 等契约；这些是新增设计建议，不是用户声称 Data Family 已有的字段。MBO 若同一时间同一 instrument 有多条事件，源必须保留序列号等额外事件键或明确聚合/状态规则，不能把二元键的重复事件一律当作非法 Daily 重复键。

di_index 是数据经济时间字段，不等同于物理文件日期，也不自动等同于 known_at。ii_index 是证券实体键，不能在 Ticker 维度做“近邻匹配”。每日、跨频和高频数据均通过同一访问协议，按源的 grain 选择正确的执行策略。

## 3. PIT Resolver 与无状态窗口合同

原合同 LT-002（强制时间契约：DI shift、alpha_offset、整体 fallback、L1/L2/L3）保持优先。使用交易日历而非自然日：

$$
b(d)=\operatorname{prev\_td}(d,1),\qquad f_s(d)=\operatorname{prev\_td}(b(d),\mathrm{di\_shift\_back\_days}_s).
$$

对 DI=d，统一 alpha_offset=1，然后逐源回拨物理文件日。请求历史窗口时规划完整必要分区（含 rolling halo、as-of predecessor），并按历史 cutoff/冻结版本检查真实 available_time、经济有效时间及完整性；不能根据今日目录 latest 回填过去。不能为匹配源数据擅自修改 di_index 记录的真实日期。若某源声明 lagged observation，应以明确的时间语义转换为共同决策坐标，而不是隐式 shift 两次。

$$
\alpha_d = F_{\alpha}(\operatorname{PITDataWindow}(d),\operatorname{config})
$$

同一 frozen input、config、code 与确定性 kernel 的 Cold Start、Warm Start、Full History、Incremental 与任意日期重算应遵守原有语义精确、数值容差和严格 bitwise 验收三层合同。L1 不依赖前日中间计算结果；稀疏状态的数据前驱可由源侧可重建 PIT 索引或历史读取提供。Rolling Ridge 的训练统计量/模型 pin 另属 L2/L3 计算状态，不混入 Raw Data 缓存。

L2 的上游 Alpha 按同一 DI 读取，且可通过 `ReadDecl(..., kind="family", purpose="reference_risk")` 额外声明风险参考源。该源独立执行原始数据的三重 PIT 门控。训练专用数据不能作为参考源。参见 [Barra 的完整示例](../quant_engine/operators/barra/README.md)。

重要例外：若 required daily partition 应到未到、未提交或 cutoff 时不可用，则整个 Alpha 及多输出组 fallback，使用上一交易日合法产物及其原始 coverage/lineage；找不到合法前值则 UNAVAILABLE。它不是普通 ticker 缺失。L2/L3 默认同 use_day 严格传播父级降级，不二次应用 raw offset。非法重复键、权重等错误按原合同隔离失败；预定稀疏事件今日未更新不等同于分区缺失。

## 4. Universal Alignment Engine：共享坐标和共享映射

数据访问层先建立本计算分片的 PIT Anchor：

$$
\mathcal A=\{(t,i):i\in U_t\}.
$$

Anchor 由研究输出坐标或明确的临时超集定义，不从某个 source inner join 偶然获得。不同 user universe 可以共享公共超集上的映射，但其输出 domain、rank、标准化等仍必须在各自 universe mask 上计算。

对每个 Data Family / 兼容键布局 / 时间匹配请求建立一次：

$$
\pi_s(k)=
\begin{cases}
j,& k\text{ 的合法匹配行是 }j\\
-1,&\text{不存在合法匹配}
\end{cases}
$$

随后用 Gather 得到数值，并显式处理 -1（不能直接用 Python 的负索引而误读最后一行）。同一行布局与时间选择规则下的若干字段共享 Map；各字段的 NaN/null/有效性仍各自管理。Map 缓存单位应是实际 alignment signature，而非 Alpha 的数据组合。100 个不同源/对齐签名可提供 1,000 个 Alpha 的任意数据组合，不用计算所有 2^100 个潜在交集。

| 源形态 | Matching Strategy | 备注 |
| --- | --- | --- |
| 同频 Daily | Exact Match | 先规范化键；同日稳定 integer ID 可用直接寻址、排序合并或向量索引 |
| 稀疏状态/Seasonal | Backward As-of | II 精确匹配；DI 匹配经济时间合法且可知状态，容许 carry 与 tolerance 由源定义 |
| Intraday/MBO | Sorted Sweep / Indexed Lookup | 按目标粒度和事件流选择，不强制构建高维全市场密集网格 |
| 已有一致 Anchor | Identity / Gather View | 不重复对齐，可共享只读视图 |

普通 As-of 的“最近记录”不具备双时间 PIT 充分性。修订较早报告期、晚到记录、同时间冲突要先解析经济有效时间、known_at 与版本优先级，再匹配状态。有限查询窗口还必须获得窗口起点前的合法前驱；流量型成交量等不能随意用前值替代。

Map Identity 至少包含：Anchor key/order/version，源快照及实际行布局与排序/过滤，时间规则/有效日期、calendar、snapshot selection、join strategy/tolerance/tie-breaker。若内存中解码列后来扩展或行集合改变，必须验证位置一致再复用，不能把 Map 当成 Parquet 的物理行号。对齐策略或快照变化时构建相应新 Map；仅切换 Coverage/Fill 时不应重建。

## 5. Coverage 与 Fill Policy 解耦（本轮最终调整）

严格分离三步：Key Matching → Output Coverage → Missing Value Handling；再由算子的 Sample Policy 决定数学计算样本。默认存储层不替研究员提前舍弃数据。

| Coverage Policy | 输出坐标 | 典型用途 |
| --- | --- | --- |
| intersection | 输入有效 Key Coverage 的交集 | Barra、complete-case 等需共同样本的运算 |
| union | 输入 Key Coverage 的并集 | 多来源 Alpha 合成，填零代表该来源不贡献 |
| left | 左输入的 Coverage | 以主数据为基准 |
| right | 右输入的 Coverage | 以右输入为基准 |
| anchor | 研究任务声明的目标 Anchor | 固定目标股票池/决策网格 |

上表 Coverage 指合法 Key Matching 后、Fill 前的结构性 Key Coverage，不是字段有效性，也不意味着所有该域中的样本均可用于回归。N 个源的交并集是对各自 mask 的 AND/OR；多输入 left/right 必须明确基准源。Union 的 Anchor 必须涵盖各合法输入覆盖（若显式限定研究 universe，则取该域内并集），避免在过窄 Anchor 上静默丢行。

Fill Policy 至少支持 keep_null/NaN、fill_zero、fill_constant，并允许按源/字段设置不同规则；其他如 custom/forward-fill 须显式声明时间和适用语义，不做默认。应区分 structural absence（未匹配 key）与 observed invalid（命中记录但字段 null/NaN/非法）；填充后二者的原始标记不能丢失，默认非法输入隔离，不因填充变合法。

手算例：

| ticker | A 原始 | B 原始 | Union 后 A | Union 后 B | A+B |
| --- | --- | --- | --- | --- | --- |
| A | 10 | — | 10 | 0 | 10 |
| B | 20 | 2 | 20 | 2 | 22 |
| C | 30 | 3 | 30 | 3 | 33 |
| D | — | 4 | 0 | 4 | 4 |
| E | 50 | — | 50 | 0 | 50 |

Intersection 只输出 B、C，值 22、33；Left 输出 A、B、C、E；Right 输出 B、C、D；Union+Keep NaN 时 A/D/E 的求和结果是 NaN。Anchor 还可包括两个源均未覆盖的 ticker；若策略允许填零，也必须保留“两源均未观察”的标记，并由算子决定是否可用。

研究员接口设计（示意，非现成 API）：

```py
a = ctx.read("data_family_a.value", lookback=60)
b = ctx.read("data_family_b.value", lookback=60)

a, b = ctx.align(a, b, coverage="union", fill_values=[0, 0])
ctx.emit(alpha_001=a + b)

# 同一读缓存及兼容的 Gather Map，可切换策略
a, b = ctx.align(a, b, coverage="intersection", fill_value=None)

# Barra 通常使用合法共同样本，不自动填零
y, X = ctx.align(alpha, exposure, coverage="intersection",
                 fill_value=None)
resid = cs.residualize(y, X)
```

AlignedSeries 最低合同：anchor_id、values、key_coverage/observed_mask、original_validity_mask、effective_validity_mask、dtype、时间语义、lineage，以及填充/样本政策。不同 anchor_id 不允许静默按位置计算。同一 Data Family 中各字段的 value validity 不同仍可共享 Key Map；即使填成 0，不得将 missing partition、无观察或非法记录伪装为真实观察。Ridge 是否把结构性填零样本加入 Gram 必须来自明确冻结的 Sample Policy；Barra 仍遵守其加权有效样本和秩检查。

## 6. Lazy Scan、Scan Fusion 与 Data Family Ring Buffer

Global Request Planner 在 DI 计算前收集全部 L1 的 Data Family、字段、历史范围、filter 和匹配语义。根据 manifest 先选合法分区及版本，合并兼容请求，再由 Polars scan_parquet 应用列投影、谓词下推。不要创建 1,000 个互不共享 scan 的 task，也不应全量加载所有表。

列投影应按实际时间范围管理：Close 需要 120 日、Volume 需要 20 日时，不因此强制读取 120 日 Volume。随机 ticker 过滤未必能裁剪 Parquet row groups，根据 profile 选择全必要横截面解码后 gather 或 predicate filtering。读请求合并必须受内存预算与访问权限/版本语义约束，避免过宽的 scan 抵消复用优势。

双层可丢弃缓存：

| Layer | 缓存单元 | 负责消除 |
| --- | --- | --- |
| Raw Data Ring Buffer | Data Family + file day + snapshot/version + 列/过滤布局 | 过去重叠窗口的打开、读取、解码 |
| Alignment Ring Buffer | 上述合法快照 + Anchor/匹配请求签名 | 过去重叠窗口的匹配、排序、索引构建 |
| 可选 Hot Block | 已对齐字段 + mask/版本 | 重复 gather |

同一 Family 的 5/20/60/120 日请求共享其必要最大窗口内的实际日期×字段缓存（可以是分段的，有预算和驱逐策略）；不为每个 Alpha 复制整个 ring。DI 从 d 移到 d+1 时，常规 60 日连续窗口保留 59 日、加载一个新增日，按需释放无消费方的历史 block。不同源的 DI shift 由 Resolver 计算，不强行让各源新增相同物理日。

若旧历史修订、合法快照、ticker universe 或匹配规则变化，按相应身份重建/失效相关数据与 Map；历史 as-served replay 保留原始版本，可同时存在不同快照，禁止缓存任意“最新”值。按日期缓存的精确 Map 只有在 Anchor/行布局/版本一致时才直接复用；As-of 更新可能影响多个日期的映射。缺失/迟到状态应由 Manifest 重新解析，不能永久负缓存。缓存键应使用权威快照/布局标识，不要求内容 hash 所有上游数据。

## 7. Dask 执行策略：DI-first + 时间分片

```mermaid
flowchart TD
    A["Alpha metadata / Data Family registry"] --> P["Global Request Planner + PIT preflight"]
    P --> S["Lazy projected Parquet scan"]
    S --> B["Raw Data Family Ring Buffer"]
    P --> I["Canonical Anchor"]
    B --> M["Shared Alignment Map Ring Buffer"]
    I --> M
    M --> C["Coverage / Fill / Sample policy"]
    C --> E["Vectorized L1 Alpha kernels"]
    E --> L["L1 -> L2 -> L3 use_day DAG"]
    L --> O["Atomic output + metadata + lineage"]
```

默认在 Worker 时间分片内 DI-first：同一 DI 所有相关 Alpha 共享读取及对齐；内存不足按共享依赖组分批，优先 data locality。Dask 负责粗粒度连续日期分片，Worker 本地保留 ring，仅返回分区路径/状态/诊断，不把巨型数据送回 Scheduler。历史 halo、as-of 前驱和上一个合法 fallback 输出由计划解决；拟合状态按 LT-TC02 处理。

```py
for di in shard.trading_days:
    plan = planner.resolve(di, registry, snapshot_pin)
    preflight = resolver.check(plan)
    buffers.advance(preflight.ready_inputs)

    for alpha_group in preflight.execution_groups:
        if alpha_group.ready:
            output.stage(di, alpha_group.compute(ctx))
        else:
            output.stage_fallback_or_unavailable(di, alpha_group)

    output.commit(di)  # atomic data + lineage
```

上述是顺序语义示例，不排斥在同一 Worker 对可兼容 Alpha 做多日向量化 block；对不同日的 fallback、PIT 和输出必须等价。若 Incremental Job 每日都是新进程，Warm ring 不会自动跨日存在；冷启动仍可消除同一 DI 内跨 Alpha 重复 I/O，要消除跨日重叠 I/O 则需可长期存活 Worker 或由权威快照重建的本地读缓存。不能因此要求昨日 Alpha 中间状态存在。

## 8. 性能原理与已运行的微型验证

理论 I/O 请求数：对单个每日一个文件的源，T 个输出交易日、W 日窗口，naive TW，单连续 Ring Buffer 理想 W+T-1；P 个独立日期分片且每片冷启动时约 T+P(W-1)，不包括修订、额外列读取、稀疏前驱及故障重试。

假设 1,000 Alpha、100 Data Family、每 Alpha 随机消费 5 个源、每个窗口 60 日、T=2,500，所有源持续被消费且每源每日一个文件：

| 组织形式 | 理论逻辑分区读取请求数 |
| --- | --- |
| 独立逐 Alpha 逐日读 | 750,000,000 |
| 每 DI 共享 | 15,000,000 |
| 每源连续共享 ring | 255,900 |

后两者约 58.6 倍逻辑读取次数差异。**这些不是实测耗时，不应乘作端到端加速倍数。** OS page cache、Parquet row group、解码、跨 worker halo、版本及字段投影均影响真实成本。

先前对话中已实际运行的单次 NumPy 内存微基准（不是生产 Benchmark）：20 日、58,191 个 irregular Anchor、100 个随机 coverage 源（22%–95.4%）、1,000 Alpha、每 Alpha 随机消费 5 源。固定 seed=261217。以同一向量化 exact searchsorted/gather 和简单 Alpha 求和对比组织方式：

| 路线 | Map 构建次数 | 实测总时间 (s) | 相对于独立匹配 |
| --- | --- | --- | --- |
| Per-alpha match + gather | 5000 | 9.211 | 1.0x |
| Shared Gather Map | 100 | 1.042 | 8.8x |
| Shared Aligned Block | 100 | 0.591 | 15.6x |

三个输出流的 SHA-256 digest 一致。100 个 int32 Map 约 23.28 MB。测量范围仅内存 Exact Matching 与简单求和（含准备、输出校验）；无 Parquet I/O、双时间 As-of、Rolling 或 Dask，单次运行未评估方差，不可代表实际系统性能。该微基准说明随机 coverage 不妨碍复用单源映射；内存中复用同一份对齐值还能减少重复 gather。不能承诺所有随机组合均共享 Map：不同 horizon、目标 Anchor、PIT/tolerance/filter/row-order 产生不同 signature。

一般 20 日×3000 ticker×100 个 int32 Map = 24 MB（仅索引）；同样规模全十年 2500 日约 3 GB。因此应采用 bounded time shard / hot cache，不一次性物化所有源和历史。

## 9. 新增 TC03：Shared Alignment & Ring Buffer Benchmark

与原有 TC01/TC02 并列的新增测试范围（本页内登记，未来如有需要拆出完整测试页）。须先证明正确性，再实施快路和性能评估。开发顺序建议优先实现 Data Access Engine，随后复用在 Barra 与 Ridge 中，避免两个专项各自实现对齐/读缓存。

Mock Data：合成 Data Family Registry（差异列名、日历、lag、dtype），每日 Parquet、不规则 ticker universe 与随机 key/field mask；共享行布局多列，独立 & 相关 coverage；稀疏版本/迟到修订、完整空分区、缺失或非法分区、跨窗口历史前驱；高频事件可在扩展阶段引入。生成时固定 seed 并记录 manifest、known_at 与 revision，不使用真实市场数据。

| ID | 必须验收 |
| --- | --- |
| A01 | 各 Data Family 的 di_index、ii_index 自动映射；乱序、多字段、重复键策略与正确的业务/物理时间区分 |
| A02 | 随机 coverage/排列/Universe 变化下 exact map 与独立 canonical join Oracle 一致 |
| A03 | backward as-of 与双时间独立 Oracle 一致，涵盖 tolerance、原始变更、修订、截止前后版本及历史前驱 |
| A04 | Intersection、Union、Left、Right、Anchor 及 N 源策略，输出 key/order 与原始 masks 一致 |
| A05 | keep NaN、zero、constant、按源设置 fill；真实零、结构缺失和字段 null 可区分；覆盖两源均无记录 |
| A06 | 同一映射签名切换 Coverage/Fill 不新增 Map build；字段共享 layout 可复用；layout/snapshot 变化正确失效 |
| A07 | 真实 Parquet 的日期裁剪、列 projection、predicate；与无下推的参考结果一致；确认读取文件/列/实际字节而非空口估计 |
| A08 | 同一 DI 1000 Alpha 重复请求共享 scan；不同 horizon/fields 只读缺失且必要块；预算驱逐/重复加载正确 |
| A09 | 60 日 window 移动的 Raw/Map ring 命中；稳定源理论只新增一天文件，记录实际 cold/warm I/O/解码/map builds |
| A10 | 缓存全部关闭、冷启动、温启动、full history、incremental、不同 Dask 切块的 key/coverage/status/lineage 和数值结果一致 |
| A11 | 缺 required partition/晚到未就绪触发整体 fallback，合法空快照与低频预定不更新不误判；fill 不绕过，版本更改不污染历史重放 |
| A12 | Barra 对有效 mask 样本仍满足正交性；Ridge 是否纳入结构填零样本由已声明 sample policy 控制，复用已有 TC01/02 oracle |
| A13 | 扫描融合、缓存、align、算子、Dask 单独计时；peak RSS、读取次数/字节、Map builds/hit、任务/传输、写耗时；固定测试输入、硬件/线程/版本、冷温区分 |

规模网格：Alpha=100/1,000/5,000；Data Family=20/100/500；Coverage=1%/10%/50%/95%/100%；相关和独立 mask、随机组合；Window=5/20/60/120；单进程/Dask 时间片；Daily 与 Seasonal 先验，Intraday/MBO 后扩展。正式 Benchmark 应分阶段报告 Independent Join、Shared Map、Shared Block、共享 Scan、共享 Ring Buffer 的增量收益及总耗时 P50/P95。优化期望是相同独立数据请求数下 Alpha 数量增长不导致 Map builds 和 I/O 同比例增长；最终数值门槛须本机测量并冻结，不把上述 15.6x 或 58.6x 当硬性生产速度保证。

## 10. 开发决议与边界

- 已确认的约束：Data Family 统一管理、DI/II 双键、无状态 L1、按需 Scan、共享 Ring Buffer、可选 Coverage 与 Fill、PIT/整体 fallback。
- 推荐而未强制具体实现：Data Access Engine 模块划分、压缩 bitset、直接地址 Map、按 DI/依赖组批处理、缓存粒度及 warm worker、TC03 实验规模。
- 在外部接口上，所有 Alpha 通过受控 ctx.read/ctx.align 声明输入，而非直接拼文件路径、Pandas merge 或自由改变时间语义；允许用户自行表达 Coverage、Fill 和 Sample Policy。
- 不额外要求永久数据副本或所有历史 Dense 化；正确性只依赖合法输入快照和可复现 kernel。严格遵守既有输出声明、多字段一次 I/O 与 L1/L2/L3 依赖。
- 本契约已由 `quant_engine/access/` 实施。TC03 的夹具生成器（`mock/tc03.py`，同时写出夹具自带的 Data Family JSON）、种子 Data Family（`configs/families/`）与验收条目（`acceptance/test_matrix.csv`）均在仓库内，不依赖外部 Notion 页面。

## 关联文档

- LT-001 — 补充 Alignment Engine 与 Scan Fusion/Ring Buffer。
- LT-002 — PIT、DI shift、整体 fallback、L1/L2/L3。
- LT-TC01 — 共同有效样本上的正交投影。
- LT-TC02 — sample policy、每日 Gram、Rolling 与 Expanding。
