# 验收协议：先正确性，再性能

## A. 不可降低的 Gate

- Input identity: 交易日历、永久 ID、源版本、feature order、label/weight/样本 mask、DI shift、known_at 全合法。重复键、负权重、inf 的错误不得转成正常 missing。合法 NaN 由每个算子定义。Manifest 在截止时刻不可用=不可读。
- Semantic Exact: Full History / Incremental / restart / random time blocks / workers changed 的 use_day、instrument_id、有效覆盖、NaN 位、训练日期集合、sample_count、source refs、model pin、fallback depth/reason 完全一致。
- Numerical tolerance: 对同一冻结数据独立 reference 比例误差计算。Barra 主要 reference 是 Q_I 直接 SVD（threshold=1e-12 relative）；原始 SX_I SVD 为独立业务核验，阈值约定不等价单独报告。按旧 solver contract，weighted forward error ≤1e-8，raw forward error ≤1e-8，分别分母为 max(||z||,1e-30) 与 max(||y||,1e-30)。检查归一化正交残差和原始风险列暴露，不能通过截断掩盖未中性化的风险。高 leverage、weak directions 及近阈值要独立高精度验证，不能只用 Gram/QR/SVD 互相比对；无法认证 quarantine。
- Ridge: sum-loss，λ>0，一次加入；J 日贡献对照 atol=1e-8 rtol=1e-10；β vs augmented raw reference atol=1e-9 rtol=1e-9；正规方程 relative residual ≤1e-10。依照实际尺度报告相对和绝对误差，不擅自放宽。窗口日期和模型 pin 必须精确一致。infer 值及缺失掩码单独比较，初始 atol=1e-9 rtol=1e-9（新增建议，需按业务单位确认）。
- Unified Equivalence (O2 closed): 语义、键、状态、有效覆盖与缺失掩码完全一致，叠加数值容差（Barra ≤1e-8 相对误差 / Ridge 1e-9 / access atol）与横截面 Pearson 相关 ≥ 0.999999；`bitwise_equal` 降级为诊断字段（diagnostic-only），不再作为跨机/多线程上线门禁（生产发布门禁仍受 D1 `max_fallback_depth` 约束）。
- Failure explicit: failed / unavailable / fallback / quarantined 不是普通 null，不输出伪 fresh，不忽略异常样本。mock 参数、seed、版本、失败路线全部可追溯。
- Atomic publication: stage, verify, commit；checkpoint/model 候选与 pin 分离。重复键重试不重复入队或发布，半成品不可见。数据修订不得覆盖旧已服务产物。

## B. 预期（非实测与非上线 SLA）

### TC01 Barra
在 N=3000、r=60、M=400、coverage=95%、K=20 shared masks 的理想场景：

| 比较 | 构建 Gram 的乘积项 |
|---|---:|
| 每 alpha direct | 4,104,000,000 |
| 按 mask group direct | 205,200,000 |
| 允许补集合并 | 10,800,000 |
| RHS + 投影两次 dense GEMM | 144,000,000 |

补集构建的理想降幅约 99.74%，**不是总体速度**；高 leverage、病态、数值证书拒绝时改用 direct/SVD，计入所有时延。每日 Q=1.44MB、Y/E 各9.6MB 是基础数值载荷，不含缓存、解码、临时阵列与峰值 RSS。

必须与 direct raw / Q per alpha / grouped / dense / Dask 依序配对；报告：
- source scans 在固定源/日/alpha group 内只一次（cold prep 与重试/不同源说明）。
- prepared basis 一份 /合法 source version × weight definition。
- factorization 按精确 mask 和 policy 复用；无重复分解同组多 RHS（回退检查可独立增加成本，记录路线）。
- 每例 direct/complement/verified SVD/high-precision/quarantine 数；所有未发布和 failed 也计入。
- 数据对齐、compute、verify、write 的 P50/P95、file open/bytes/peak process and aggregate RSS。

### TC02 Rolling WLS Ridge
固定 2520 交易日、暖机512、63 日季度、gap6、32 次 expanding 拟合的理想例：49,200 raw-day Gram builds → 2,514 unique daily builds，减少约 19.57 倍原始历史构造工作，非端到端 SLA。K=100 完整 J 83,232 bytes/day，2520 日约209.74MB，120 月块约9.99MB；63 日增量 J≈5.24MB。若缓存已经构建，warm fit 不读取旧 raw-day 特征；补未生成的成熟日仍需要原始读取。
- 日贡计数严格按实际唯一参与日期/版本；warm fit 旧日 raw read=0（合法缓存命中场景）。
- QL vs distinct days for rolling；新旧日期集合及 n_used 正确；infer raw label/weight/Gram 读取=0。
- 历史目标 warm quarter merge <500ms、ridge solve <50ms 仅为期望，现场报告达到或未达；无硬件可承诺时不作为 correctness 判定。

## C. 实验设计

每个可运行 scenario 至少一次 warm-up、5 次 timed repetitions，报告 P50/P95 和原始 wall-time；超过可用机时/资源可记录实际次数、profile、STOP_REASON，不捏造。冷缓存清理只能针对临时缓存，不能删除真实源、历史提交产物。标注 cold/warm、是否预分解或预计算、实际 profile/CPU/线程/BLAS版本。重复读取不含 OS page cache 字节与逻辑文件字节区别；如果无法测物理字节，报告逻辑字节、明确 method。Peak RSS 既可 per process 也可 aggregate，但必须标注。

参照 test_matrix.csv 的编号逐项报告。结果模板：
- correctness_template.csv：每个 mandatory ID/variant 一行 PASS/FAIL/NOT_RUN/QUARANTINED，带 evidence 路径、误差/范围。
- timings_template.csv：每条 timed run 一行，不仅最终聚合。
- run_manifest_template.json：记录实际环境、profile、seed、配置及可复现 CLI；禁止抄入示例值作为实测。
- REPORT.md：算法选择、理论对照、计时、失败、依赖/假设和下一步。明确本地 Agent 已选用的模型（只有运行宿主可证时才填）。
