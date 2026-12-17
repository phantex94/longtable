# 开发包交付前 QA

日期：2026-12-17。范围仅为离线开发包本身，不代表计算引擎已交付。

## 已实际执行（不是预测）

环境：Linux / Python 3.12.16 / NumPy 2.3.5 / Polars 2.2.0。

命令：`python -m unittest discover -s checks -v`（Polars 在本次 QA 环境内已装入临时依赖目录）。

结果：**12/12 PASS**，无跳过。包括：
- 9 项独立数学及 mock array/time 契约 smoke：NaN mask 反例、WLS raw/basis 一致性、空样本与零秩及非法输入、两日 Ridge 手算、确定性数据、共享 mask、日历、时间故障及 label 成熟。
- 3 项实际 tiny Parquet 序列化与回读，验证文件存在、schema、manifest row count、版本及时间字段、合法空快照和缺失记录，以及拒绝覆盖原始 fixture。

| Case / scenario | Parquet 文件 | 总行数 | committed 空快照 | 声明缺失 |
|---|---:|---:|---:|---:|
| Barra / timing | 25 | 272 | 1 | 2 |
| Ridge / timing | 67 | 388 | 1 | 2 |
| Barra / invalid | 26 | 298 | 0 | 0 |

这些是合成夹具体量，不是计算吞吐量。默认 tiny 随机种子固定在配置中。

## 尚未执行，交给本地 Agent

- 真实 LongTable engine、跨 worker Dask 调度、PIT 查询与全链路 L1→L2→L3 实现。
- acceptance/test_matrix.csv 的 40 个必验条目均保留 NOT_RUN；本包 smoke 不能替代该矩阵。
- 全历史/增量及时间分片一致性、内存及 I/O 吞吐、真实端到端 Barra/Ridge 性能实验。
- 用户硬件上的性能目标和数值边界审查。性能数字均保留为目标、估算或原始笔记的历史预期，禁止认作本次测量。

所有依赖并未随包 vendored。仅模拟 raw 输入，不包括真实市场数据；本地可安装依赖后重新生成。四篇主文及两个数学契约已随包提供，原始链接仅作历史溯源，无需读取 Notion。
