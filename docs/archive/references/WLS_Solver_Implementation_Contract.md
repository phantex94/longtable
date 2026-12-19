> 旧离线数学契约。其引用的外部来源仅作历史 provenance，不是开发依赖。本包 docs/ 与 acceptance/ 已包含实际开发契约。

# Practical WLS Solver Discovery Lab — 工程实施契约

版本：2026-12-04 / Strict MVP，**仅供离线评审，不具备上线批准**。

来源：[SK-16 AutoDiscoLS](https://app.notion.com/p/42bd5db57dae814d9ea7c429ebb951dc?pvs=204)；[Barra WLS 缓存](https://app.notion.com/p/405d5db57dae81d5a87bd0d2d1236fcc?pvs=204)。

## 1. 业务与数值语义冻结

- 每日、PIT、按不可变股票 ID 顺序绑定加权设计 Q、s=sqrt(w)、暴露/权重/上游快照版本。只读取明确授权的合成工作负载。本 Lab 不触碰真实数据或生产仓库。
- 有效样本 mask 由业务合法性及 alpha NaN 共同确定；无穷值拒绝，不当 NaN；零权重须由上游按冻结约定排除，正权重进入消费端。不要按数值便利性改变 mask、删行业、增 ridge 或自动改变权重。
- 参考数学对象为存储的 float64 Q_I 与 z=fl(s_I*y_I)，以二者的准确存储值为输入。目标 e=diag(1/s)(I-P)z。主缓存须保留业务所需列空间。测试秩合同：σ_j(Q_I)>1e-12 σ_max(Q_I)；严格大于，边界用高精度裁决；若业务希望 exact-rank 或原始 SX 的阈值，此合同必须另行审批，绝不能假定在非正交坐标变换下数值秩合同不变。
- 误差预算：weighted ||r-r*||₂ / max(||z||₂,1e-30) ≤ 1e-8；raw ||e-e*||₂ / max(||y||₂,1e-30) ≤ 1e-8。应以真实业务单位重新审定，尤其是弱流动性行和风险暴露限额。禁止将近零最优残差用作单一相对误差分母。若要从精确 s*y 而非存储的 z 出发，另加输入乘积误差，并预算公共基生成/序列化误差。
- 空 mask 与精确零设计分别显式返回 EMPTY 和 EXACT_ZERO，后一种保留原 alpha；非零设计不得因为损坏的 Gram 判为零秩。Truncated rank 只承诺对保留子空间中性，原始风险列的暴露需另报，不用截断消除业务风险约束。

## 2. API 与缓存

输入：`Work(Q: float64[N,p], s: float64[N], Y: float64[N,M], cache_version, gram_version)`；实际 API 需补充 `asof_date, asset_ids, exposure_version, weight_version, universe_version, rank_policy_id, tolerance_policy_id, solver_version, layout_id, dtype, backend_id`。输出：`residual[N,M]`, `weighted_residual[N,M]`, `released[M]`, `certificate[mask_group]`, `cache_version`。`strict_api.solve_strict()` 为离线原型。

主缓存：Q、s、G0=fl(QᵀQ)、δ0 的计算精度及误差上界，带不可变哈希；mask key 包含主缓存身份、日期、股票顺序哈希、mask 的精确 packed bytes/length、秩/容差版本、数值后端/精度、求解器版本。哈希用于定位，实际 bytes equality 消除碰撞；严禁跨日期/权重版本/股票排序复用。因子缓存不保存 RHS：同 mask 可共享 Gram/Cholesky、QR/SVD 子空间、谱界，H 与每条信号的残差证书仍逐次验收。原型测量的是批内 mask 复用，不承诺跨批因子缓存收益；生产 LRU 按 bytes 上限、并发单飞、只读引用、版本切换清空。

## 3. 路由、硬门控与状态机

1. VALIDATE：dtype、shape、ID 对齐、版本、有限输入、正权重、浮点尺度/异常。默认采用 direct-first（开发集冻结）。选择补集时只用可信 G0，不以 I 替代 G0，且审计 δ_comp。允许离线搜索 mask 密度/能量路由、GEMM layout、缓存与稳定分解；不可修改目标、阈值、验证代码。
2. CERTIFIED_GRAM：直接或补集 Gram。δ_G 预算 + 保守 Gershgorin/Weyl 下界 L>0，并有 L>(rcond||A||F)^2 才能尝试正规方程。Verifier 独立重构 r=z-Ac，重新从 A 计算 Aᵀr；证书 B_r=δ_r+(||fl(Aᵀr)||+δ_g)/sqrt(L)，raw 预算另验。拒绝后进入 L2，不静默用 G 的伪逆代替真实设计的秩。
3. CERTIFIED_SVD：float64 SVD 的近似 U、Σ、V，扩展精度检查重构和正交误差，利用极分解修正、Weyl 奇异值区间、Hermitian dilation 子空间分离建立投影算子误差界。仅秩区间清楚、forward bound 双空间均合格才发布；QR 和 SVD 相互一致只作为诊断，不能替代证书。
4. CERTIFIED_MP：在原始 A 上用 80 decimal digits 高精度直接 Gram/eigsy，核对 λ 阈值、分解误差，直接验算 AAᵀB−BΛ 并结合谱间隙、左基正交性建立 projector bound，再验残差输出转换与除权误差。独立高精度直接 SVD 用于裁决器测试。MVP 上限 A.size≤13,000、p≤16（演示预算，不是生产阈值），超过上限不释放。生产需明确 CPU/内存预算、超时机制和独立离线裁决队列；超时不能隐式降精度。
5. PUBLISH 或 QUARANTINE：每组、每列证书满足冻结预算才可发布。拒绝时输出结构化错误（rank_ambiguous / forward_budget / mp_budget_cap / nonfinite / stale_cache 等），`released=false`，不能把占位 NaN 当成正常业务缺失。不得回写旧残差冒充当前计算。严格发布白名单仅 certified_direct / certified_complement / certified_svd / certified_mp / empty / exact_zero；早期 checked_fallback 状态仅实验观察，不可发布。

## 4. 数值证书字段

`family/seed`（合成实验）、`cache_version`、`mask_hash`、n,p、列号、status、released、attempts；Gram 路径：δ_G、Gershgorin、round_guard、L、||A||F 上界、gradient norm、weighted/raw upper bound ratio、reason；SVD 路径：rank interval、U/V 正交缺陷、谱间隙、projector_error_bound、误差预算；MP 路径：dps、rank、λmax/λmin、Gram-eigen 误差界、AAᵀB−BΛ 误差界、gap、正交缺陷、projector bound、weighted/raw ratio、原 SVD 尝试。生产补充时间、设备/BLAS、policy/commit hash、asset_ids hash、原始输入快照、cache provenance、资源消耗、重试次数及分组内逐列证书；MVP 每组记录最坏列而非每列单独界。

## 5. 独立验收与实验协议

- 分开 proposer、reference、verifier；冻结精度及工作负载，开发集选路径，独立种子验证。既有 41.86ms 仅历史结果，不重复、不宣称跨机器速度。先看逐实例正确性，再配对计时 P50/P95、几何平均比、fallback/censor 及端到端 I/O，按 mask 密度、rank、leverage、weight spread、RHS 数分层；严禁只在合格子样本上报告速度。
- 每次变更用独立 80+ 位直接 SVD 对高 leverage、近阈值、旋转弱方向、尺度、零/空 mask、极小样本裁决，尤其检验参考自身。真实数据只能在另获授权的只读 PIT shadow 阶段使用。
- 逐列硬验收：weighted/raw 误差预算、原样本 mask、NaN/inf、实际数值秩、增量/full parity。建议追加按行业及流动性桶的暴露报告、权重乘积误差、独立原始 Barra WLS 比对、非等秩合同专项、跨硬件/线程/BLAS、异常输入、主动取消及资源超限测试。真实数据和 I/O 未测试；本次 7 项输入/缓存预检均通过。
- 现有实验明确揭示：未验证 direct/complement Gram 出错；初版 QR/SVD 交叉检查可能共同错；近阈值 float64 ground truth 可错。绝不能将 V1/V2 的 0 个相对 float64 参考违规当成绝对正确性。

## 6. 工程落地顺序（不修改生产仓库）

P0：固定业务 rank/tolerance、版本与 status，独立 Verifier 模块、禁用未经验证零秩、缓存完整性；保留已有快路径，不影响生产，离线回放。
P1：按真实授权工作负载 profile；批内/跨批 factor cache 及高杠杆分层。先确认验证开销是否低于节省，报告实际 fallback 率；自动发现只搜索安全路由、证书实现和布局。
P2：优化正向误差证书（预缓存行能量、可信谱界、rank gap、批量梯度、QR 预条件及扩展精度 kernel），评估跨平台 longdouble（可能等同 float64）、任意精度库和超时。MP 回退在实验中为秒级，不把它放入无预算的高吞吐路径。
P3：独立 code review + shadow + 按明确的精度、资源、稳定性门槛批准；按版本可回滚，不绕过证书。Lab 的 Python 用全局 verifier 注入模拟路由，不能多线程复用；生产应依赖注入、不可变数据、缓存隔离，先完成正式数值分析与向外舍入验证。

## 7. 已知局限

全部误差界在标准正常范围浮点模型、可信缓存与正确运算实现条件下成立；MVP 使用保守膨胀而非逐操作向外舍入区间，不是形式化证明系统。长双精度诊断在本机有效，其他平台可能不可用；MP 的诊断使用 mpmath 高精度并有有限预算，不保证任意极端实例均可发布。主缓存 Q 的历史生成误差、原始暴露坐标的 rank contract、真实业务截断风险、I/O、进程并发和生产 SLA 未验证。预检通过不等于中间表达式全范围安全。生产应加入尺度归一化及区间/异常控制。首轮计时仅内存且不同规模，不能与 41.86ms 相除。严格大矩阵复验采用一轮 wall time（非稳健性能基准）；仅在发生冲突的组上使用高精度裁决，非 320 列全量 MP oracle。
