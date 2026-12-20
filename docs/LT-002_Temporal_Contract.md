# LT-002｜强制时间契约：DI shift、alpha_offset、整体 fallback、L1/L2/L3

> 本地离线转存；内部页面引用已转换为相对路径。强制契约 LT-002 优先；当前实现与验收决策参阅根目录 AGENTS.md 和 acceptance/。

> 这是本项目最优先的工程契约。用户在 2026-12-17 补充的 alpha_offset、DI shift back days、整条 Alpha fallback、L1/L2/L3 分层覆盖早期设计中的任何不一致约定。其余两份 Test Case 和架构主文均必须遵守本契约。

# 1. 用户的原始补充（保留原文）

1. 上游在 Parquet 存储的时候，会带有一个叫做 DI shift back days 的东西。
2. 整个产出 Alpha 的时候，会有一个时间指针回拨的设置。总的来说，当指针拨到 time = DI 的日期时，我们默认 Alpha 只能访问 DI 以前的数据（不包括 DI 当天），因此我们把这个参数叫做 alpha_offset，长期等于 1。
3. 另外，DI shift back days 指的是：Parquet 是按照日期以目录的形式存放，文件名当然也是一个日期，但这个 back days 指的是我们会相对于文件名的日期回拨多少天。这主要是为了预防某些文件虽然是当天更新的，但更新时可能已经在盘中了，导致我们无法在开盘前拿到，这是一种妥协的设置。

另外就是一些情况的 fallback 设计：我们不能指望上游的 Parquet 每天都稳定更新，这个时候我们需要对上游数据缺失进行防御。

也就是说，如果我指针拨到了 time 等于 DI 的日期，我们现在设置了 alpha offset 和 DI shift back days，去请求对应时间窗口的数据时，如果我们发现最新的数据不存在，那么整体这个 Alpha 就 fallback 成它上一个交易日。

还有一个注意事项：

Alpha 的种类会分为 L1、L2、L3 三种：

- L1：指只消费固定的 Parquet 数据产出的 Alpha
- L2 Alpha：指消费 L1 Alpha 的 Alpha
- L3 Alpha：指在所有的 L2 Alpha 汇总出来的最终几个信号

L3 和 L2 没有什么区别，关键点在于 L2 Alpha 通常是对 L1 Alpha 运行一个 expanding 或 rolling 的 ridge regression 来实现的。

当我们将所有的 Alpha 也按照上述的 long table 方案进行存储时，需要结合我们之前讨论过的 WLS 的 rolling ridge regression 方案来做一个快速实现，这个也作为我们的第二个 test case。

# 2. 三种时间必须显式区分

| 名称 | 定义 |
| --- | --- |
| DI / use_day | Alpha 计划使用日，默认开盘前可用；输出分区日期 |
| raw_data_day | Alpha 的基础数据锚点，由 alpha_offset 取得 |
| source_file_day | 针对某一 Parquet 数据源的物理目录/文件日期，由该源的 DI shift back days 继续回拨 |
| available_time / known_at | 信息真正可使用的时间；独立于文件名日期 |
| resolved_di | 请求 DI 发生整条 Alpha fallback 后实际采用的上一合法决策日 |
| recorded_time | 本系统记录或接收时间；用于可审计回放，不替代可用时间 |

定义交易日历上的 prev_td(d,k)，k=0 时返回 d。本方案工程化解释为先做统一 offset，再做逐源物理分区回拨（若现存源配置是以 DI 为绝对基准的总回拨，接入时需明确转换为 additional shift，不得重复相加）。

$$
b(d)=\operatorname{prev_td}(d,\mathrm{alpha_offset}), \quad \mathrm{alpha_offset}=1
$$

$$
f_s(d)=\operatorname{prev_td}(b(d),\mathrm{di_shift_back_days}_s)
$$

假设连续五个交易日编号为 D0–D4，目标使用日 DI=D4：

| 源 | alpha_offset | DI shift back days | 基础数据日 | 物理分区上界 |
| --- | --- | --- | --- | --- |
| A（收盘后已稳定完成的行情） | 1 | 0 | D3 | D3 |
| B（需额外保守回拨的源） | 1 | 1 | D3 | D2 |
| C（较慢的源） | 1 | 2 | D3 | D1 |

这三个源的可用视图存在不同的原生时延，但共享同一个 DI 与同一个 Alpha 评估锚点。不要把物理文件日期当作经济事件时间，也不要因为文件名已回拨就把里面所有记录当成可用。每条读入记录及快照还必须满足有效业务时间、真实 known_at \<= cutoff(DI) 与版本冻结。对于 DI 以前的数据的约束，禁止直接消费 DI 当天发生的数据；DI shift 是防御性保守预算而不是 PIT 真实性的证明。

交易日历由市场决定，不用自然日减法；跨市场通过声明的日历与决策时区解析，而不是字符串日期运算。

# 3. 数据源与输出契约

```yaml
dataset: daily_bar
grain: daily
key: [trade_date, instrument_id]
partition_clock: source_file_day
calendar: market_trading_calendar
di_shift_back_days: 0
coverage_semantics: full_snapshot
expected_update: each_trading_session
missing_partition_policy: fallback_entire_alpha
availability_policy: recorded_or_verified_archived
```

```yaml
alpha:
  name: example_l1
  level: L1
  alpha_offset: 1
  date_basis: use_day
  inputs:
    - dataset: daily_bar
      columns: [close, volume]
    - dataset: financial_reports
      columns: [profit]
  outputs: [alpha_1, alpha_2]
  fallback:
    scope: whole_alpha
    previous_trading_day: true
    carry_status: explicit
    no_mixed_asof: true
```

源的 di_shift_back_days 为非负整数。禁止在研究代码中绕过 [ctx.read](http://ctx.read) 或直接自行拼路径实现另一套时间规则。上游完整快照若明确成功提交但股票覆盖为空，应和没有分区/未完成分区区分。一个 Alpha 包含多个输出字段时，请求的整个逻辑输出组共同决策与提交。

输出 LongTable：use_day, instrument_id, alpha_1,...；按天输出分区；Manifest 另记录 requested_di、resolved_di、origin_data_day、fallback_depth、fallback_reason、source_file_days、source snapshot/version、known_at/cutoff、依赖状态、operator_version、model_id/pin（L2）、commit_status。禁止把 fallback 产物伪装成当日 fresh 值。保留原有效覆盖；不能拿今天新增股票填昨天的信号。

# 4. 整条 Alpha fallback

> 如果依赖计划中应存在的最新源分区不存在、未完成、版本不可用或在截止时刻尚不可知，整个 Alpha fallback 至上一个交易日。禁止 A 源读今日、B 源临时单独向前找一个文件并计算一个伪造的 fresh Alpha。源的事先声明时延与运行时临时缺失是两种不同情况。

设计决策（实施建议）：优先复用上一交易日已经合法提交的 Alpha 及其 provenance；若全历史 backfill 随机分片需要重建，则用上一交易日原有 cutoff/冻结快照与相同逻辑重建它，不能用今天才知道的修订重新计算昨日产物。多天连续缺失时沿最近合法产物链显式记录 depth；缺少任何可用前值则返回 UNAVAILABLE、不凭空产生零值。生产前可为各组声明最大 fallback depth，超过后停发；用户尚未指定具体上限，不能擅自设为永远允许。

```py
def make_alpha(use_day, spec, manifest):
    plan = resolve_dependencies(use_day, alpha_offset=1, spec=spec)
    state = check_committed_sources_and_cutoff(plan, manifest)
    if not state.ready:
        prev = prev_td(use_day, 1)
        predecessor = find_original_committed_alpha(prev, spec)
        if predecessor is None:
            return unavailable(use_day, state.reason)
        return stage_carry(
            use_day=use_day, predecessor=predecessor,
            fallback_reason=state.reason,
        )
    result = run_same_kernel(plan)
    return validate_and_commit(result, resolved_di=use_day)
```

该伪代码中 find_original_committed_alpha 也可由历史计划先计算前置日；需要检测循环和版本不匹配。对预定稀疏数据源，若今天本来没有预定更新事件，不应误判缺失：可以按已声明的 PIT/as-of carry-in state 做正常读取。若应存在每日完整快照而缺失，不能自动将其变成普通稀疏状态。

如果最新分区存在、但窗口内必要历史分区缺失/损坏，不能悄悄缩短窗口；依已冻结的缺失政策判定整个 Alpha fallback 或不可用。数值算法错误（如重复键、非法权重、不可证数值解）应失败并隔离，不应伪装成数据正常缺失；业务上需要复用上一信号时，仍需显式原因和 release gate。

# 5. L1 / L2 / L3：依赖 DAG 与 shift 只执行一次

```mermaid
flowchart TD
  S["Daily Parquet sources + DI shift"] --> A["L1: fixed input Alpha"]
  A --> B["L2: from L1; Rolling/Expanding WLS Ridge"]
  B --> C["L3: final signals from L2"]
  C --> D["Published use_day LongTable"]
```

| 层级 | 可消费数据 | 时间规则 | 实际计算 |
| --- | --- | --- | --- |
| L1 | 固定上游 Parquet | DI -> alpha_offset -> 逐源 DI shift；PIT cutoff | 特征、Rolling、Barra 等 |
| L2 | L1 产物、显式声明的风险参考数据；训练另有独立 label、sample_weight 等仅拟合输入 | 消费 use_day=DI 且当前 DAG 已提交、cutoff 合法的 L1；不二次 offset | expanding/rolling Ridge、其他组合 |
| L3 | 已完成且合法的多个 L2 产物 | same-use_day 依赖，禁止隐式追加 shift | 最终信号合成；使用与 L2 相同机制 |

L2、L3 接受的是已经具有 use_day 语义的 Alpha 数据，而不是未 shift 的 raw_data_day。默认同一个 DI 按拓扑先计算 L1 再 L2 再 L3。训练标签/权重走单独声明的数据访问合约，5 日标签必须成熟；不得把 L2 的预测输出当成训练时标签。已经在另一语境明确 data_day 的旧资产必须在适配层转换一次。需要 lagged Alpha 的研究员应声明显式 lag，不得把时间错位隐藏在文件名或默认 offset 中。

L2 可额外声明 `purpose="reference_risk"` 的 Data Family。父 Alpha 保持 `use_day=DI`，参考源独立执行 `prev_td(prev_td(DI, 1), di_shift_back_days)`、已提交版本及可用时间检查。`barra/basis` 的额外位移为 1，故取前两个交易日的完整截面。该分区缺失、未提交或迟到时，整组回退，不能混用当天 Alpha 与上一版风险截面。

建议首版对父 Alpha fallback 采用严格传播：只要 required parent 为 fallback/unavailable，子 Alpha 也不进行混合 effective 日期的 fresh 计算，整体回退自己的上一合法产物。可选的未来策略（需单独批准）才允许在明确声明的同日可交易输入中消费 stale L1。L2 的模型拟合状态可随独立的已成熟历史信息正常准备，但不能由于一条 fresh 预测缺失而重复加入前日训练样本；拟合实际发布有独立 pin。训练历史中 fallback 行是否参与需要冻结政策；MVP 推荐排除或独立标记并在全量与增量中执行相同规则，避免重复计入同一原始观测。

# 6. 计划、状态与一致性

1. resolve(DI)：生成全部源分区需求、历史窗口、父 Alpha 依赖、cutoff、预计版本和状态。
2. preflight：查 Manifest，不用逐 Alpha 重复打开文件，检查是否提交、可用时间、日期范围与完整性。
3. fallback decision：在数值运算之前做原子级决策，产生 fresh/fallback/unavailable/invalid 状态。
4. execute：fresh 输入按照统一 kernel 计算；L1/L2/L3 拓扑调度；fallback 走统一 carry。
5. commit：输出与 lineage 状态一起原子提交。冷回放、逐日更新、任意时间切块都使用一致的 resolved snapshot。
6. 训练和模型版本：fit 生成候选，独立 publish pin；infer 不读取未来 label、不触发 fit、不再次 shift。

Full History 不是以今天的目录 latest 重建历史；按每个历史日 cutoff 选择历史可知版本、依赖回执和 fallback 决策。若要重演实际服务结果，读 as-served 回执；研究性更正、新数据修订生成新 snapshot，不静默替换。

# 7. 必须执行的 mocking-data 断言

| ID | 场景 | 预期 |
| --- | --- | --- |
| T-01 | alpha_offset=1 源 shift 0/1/2 | 日期按同一交易日历分别回拨，DI 数据不可见 |
| T-02 | D3 文件含开盘后才知记录 | 截至 DI 开盘 cutoff 合法才可消费；更晚版本不得泄漏 |
| T-03 | 期望的最新分区缺失 | 不做逐源替代；整条 Alpha 回退 previous DI |
| T-04 | 连续两日缺失、恢复当日 | fallback_depth 累积；恢复后的 fresh 只计算一次 |
| T-05 | 空快照 vs 没有文件 | 前者可作为已提交空覆盖；后者按缺失政策处理 |
| T-06 | 稀疏财报没有预计事件 | 正常 carry-in，不触发无意义 fallback |
| T-07 | 历史窗内部损坏或不完整 | 显式 fallback/unavailable/失败；不擅自减少窗口 |
| T-08 | L1->L2->L3 同一 DI | 只 shift 一次原始源；父级 same-use_day，拓扑顺序正确 |
| T-09 | required L1 degraded | 默认下游整体回退，禁止日期混合或重复训练贡献 |
| T-10 | 修改 DI 当日及未来源、未来修订 | DI 及更早输出与模型不变 |
| T-11 | cutoff、假期、跨年/时区 | 以指定交易日历为准，无自然日减法 |
| T-12 | full、incremental、重启、随机分块 | 相同 frozen snapshot 下，键、值、mask、fallback provenance 一致；仅在固定环境和规范计算路径可承诺逐位一致 |
| T-13 | 缓存失效/worker 失败、半写 | 不发布不完整产物；旧版本保留；重试幂等 |
| T-14 | L2 label 未成熟、修订后回放 | 不计入当天 Gram；旧日贡献不重复；明确版本更新 |

性能验收须同时记录读取次数、实际文件字节、各阶段耗时、Peak RSS 及 fallback 次数。先验对比 full 与 stepper，之后才开放真实数据 shadow。这里的追加回拨公式、严格传播及 fallback 元数据、最大 fallback 上限须配置，是为用户要求提出的工程化解释；现有生产源配置若存在绝对 DI shift 语义，接入前必须核对并显式转换。
