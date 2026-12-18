# 本地 raw mock 数据

`python mock/generate.py` 的用途是生成可复现的 *原始上游* Parquet 数据，不是 Alpha 引擎，不预生产 L1、Q、J、β 或残差。

- barra：`barra/exposure` 为 X、`barra/weight` 为正权重、`barra/raw_alpha` 为共享因子驱动的 y（按组 NaN mask、乱序 ID）；由本地代码在 DI 时通过 PIT 读取 raw，并生成 Basis + L1 residual。
- ridge：`ridge/raw/pv` 与 `ridge/raw/alt` 分属不同 source group，各自 coverage/shift；后者额外回拨 1 日、下一交易 session 11:00 才可用。label 按 sample_data_day=t 写文件，同时指定 available_time=t+gap 18:00；y 为模拟 scalar target，不能当作真实 5 日收益。Tiny 的 gap=2/refit_every=4/warmup=4 属于快速数学演示 series；Dev/Realistic 保留原 gap=6/512/季度日程。权重冻结，与拟合系数无关。
- 每 5 个交易日有一次 sparse seasonal event（下一交易日 11:00 可用）；其余日没有预定事件，不应该被判为 required daily partition 缺失。
- ID 为稳定整数，5 日后少量成员更换；mock 日历包含显式合成假日，按 `calendar.json` 而非自然日推进。
- `partitions.jsonl` 是 mock archive 的入站 1 行 1 版本数据。如 `status=missing` 表示预期分区未提交，且 path=null；`committed,row_count=0` 表示明确的空快照。目录内可能有比历史 cutoff 晚的修订文件，不准仅看物理文件存在就使用。
- 根目录 `run_manifest.json` 最后写入，若缺失/非 complete，则不视为完整 fixture。生成器拒绝覆盖任何非空 output 目录。

## 实际生成的故障

`base` 正常版；`timing` 将目标 raw alpha/pv 在日索引2、3缺失，索引5延迟到下一 DI 12:00，索引6保留 r0 和更晚可见的 r1，索引7为合法空快照。Ridge 标签索引5晚两个 session。加入跨日期相同 ID、群组覆盖差和稀疏季节状态。Tiny 覆盖所有故障，dev 可覆盖成熟、暖机和季度。严格依靠 manifest 验证而非重新读取 Notion。
`invalid` Barra: 日1负权重，日2重复 Alpha 键，日3 inf，日4零权重和 Barra 轴外 ID。Ridge: 日1负权重、日3 inf、日4零权重。

Barra 可额外选择 `--mask-case independent|high_leverage_missing|empty|exact_zero|rank_deficient|near_threshold`，`--coverage 0.1` 等。数值秩测试还应使用 hand-crafted tiny matrices，特别是旋转弱方向及精确阈值，应由独立高精度参考判定。接受清单中跨市场、崩溃、中途写失败、复杂历史修订和 bitwise 等测试需要 Agent 扩展夹具，**不是 generator 已经全部涵盖的断言**。

示例：

```bash
python mock/generate.py --case barra --profile tiny --scenario timing --out data/t01
python mock/generate.py --case barra --profile dev --mask-case high_leverage_missing --coverage .95 --out data/b_leverage
python mock/generate.py --case ridge --profile tiny --scenario timing --out data/r_timing
```

`--dry-run` 检查 arrays、时间 metadata、计划写入数量，不写实际文件；除 tiny 外仅预览 2 日。Mock generator 的基础数组和 dry-run 经过 smoke，真实 Parquet 输出检查请查看包内 QA 报告；在本地安装 requirements 后首先实际运行 tiny 并 round-trip 校验。

## TC03 mock Data Families（LTQE-6）

`python mock/tc03.py --out <dir> [--tickers 40 --days 30 --seed 261218]` 写出 `families/*.json`、`symbol_master.json`（ticker 字符串 → instrument_id，含一次改名 T007→N007、一次退市、一次新上市）、`calendar.json`、`partitions.jsonl` 与 Parquet。各 family 列名、dtype、lag 不同：`tc03/market`（Date 列 trade_date、ticker、乱序行、字段 null、一行晚于下一 cutoff 才可见）、`tc03/risk`（int yyyymmdd、lag 1、与 market 相关 coverage）、`tc03/flow`（文本日期，独立 coverage；缺失 / 损坏 / 晚到 / 合法空分区各一）、`tc03/fundamental`（sparse，report_date 经济时间、r1 晚到修订、后续文件重述旧报告期、as-of tolerance 12）、`tc03/events`（事件键 + seq tie-breaker）。只写合成数据，`mock/generate.py` 未改动。

## TC04 mock analyst EPS（LTQE-5）

`python mock/tc04.py --out <dir> [--profile tiny|dev|realistic] [--seed 261219] [--shift k] [--fault kind@index ...]` 写出 `families/analyst/eps.json`（multi_value，复制自 `config/families/analyst/eps.json`，`--shift` 覆盖 di_shift_back_days）、`symbol_master.json`、跨年末且含假日（2020-12-25、2021-01-01 等）的 `calendar.json`、`partitions.jsonl` 与每 session 一个发布日分区。每行一条预测：`pub_date, instrument_id, analyst_id, fiscal_period, revision_id, sequence_id, event_time, available_time, eps, price_target`；同一 (instrument, analyst, fiscal_period) 的修订递增，instrument 1000 每日发布数按 3、5、0 循环，每 13 个 session 有一个合法空分区，约 5% 行在下一 cutoff 之后才可见（准时文件内的迟到行），约 10% 前一 session 发出、今日送达，eps 约 5% 为 null。`--fault missing|not_committed|late|corrupt|empty@index` 在副本上制造分区故障（`mock.tc04.apply_fault`）。只写合成数据。
