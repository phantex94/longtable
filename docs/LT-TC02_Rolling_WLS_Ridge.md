# LT-TC02｜Rolling WLS Ridge — L2/L3 Alpha Combine、每日 Gram、FIFO、fit/infer 与 Benchmark

> 本地离线转存；内部页面引用已转换为相对路径。强制契约 LT-002 优先；当前实现与验收决策参阅根目录 AGENTS.md 和 acceptance/。

> Test Case 02 — L2 Alpha Combine；本地 mocking data 开发规格，尚未在用户设备测量。复用已存在的 [05｜Rolling WLS Ridge｜可加 Gram、Parquet 状态与 fit／infer 双入口](archive/references/Rolling_WLS_Ridge_Original.md)，不改变它的数学目标。本案把它映射到 LongTable、DI shift/fallback、L1/L2/L3 DAG、Dask 以及完整 PIT 生命周期。必须遵守 [LT-002｜强制时间契约：DI shift、alpha_offset、整体 fallback、L1/L2/L3](LT-002_Temporal_Contract.md) 与 [LT-001｜LongTable Quant Engine — 完整架构与第一性原理 Building Blocks](LT-001_Architecture.md)。

# 1. 研究目标与数据规模

既有研究场景：10 年、每天约 3000 只股票；50–100 个已标准化的 L1 Alpha；5 日收益 Label；外部固定 sample_weight（例如 dvwgt）；前 512 个交易日启动，季度末 refit，季度内 model coefficient 冻结。现有方案是 fixed start expanding，另测试固定长度 rolling，窗口 L 独立于 512 日启动条件。测试 50 / 100 / 200 维，不能把增广 Gram 的压缩率推广到维度极高的任务。

本案证明三件事：

1. LongTable 不会导致每季度重算所有历史股票的 XᵀWX；日级充分统计量可以压缩历史。
2. PIT 数据可用性、DI shift、L1→L2→L3 和整体 fallback 不改变既定训练及推理语义。
3. 缓存、Dask 时间分片和 fit/infer 双入口可实现 full / incremental 等价、重启恢复及可测性能收益。

L1 资产为 use_day × instrument_id 对应多个 Alpha 列。L2 Arrow/Dense Block 在每个日内按固定 Feature manifest 对齐；L3 为 L2 合成的最终信号，可以沿用相同 fit/infer、DAG 和输出机制（非线性 L3 需声明自己的算子）。训练权重 w 与模型系数 β 不同；二者不是最终资金仓位。

# 2. 第一性原理：每日 Gram 是平方损失的充分统计量

设第 t 个样本日（sample_data_day）有 N_t 条有效股票观测，K 个已标准化 Alpha：

$$
X_t\in\mathbb R^{N_t\times K},\quad y_t\in\mathbb R^{N_t},\quad W_t=\operatorname{diag}(w_t).
$$

同日选择统一训练有效行：所有参加特征、y、w 有限，w>0，符合历史 Universe、成熟及 fallback 策略。零权重不参与；负权重/inf 为错误。不同 feature coverage 不得各自使用不同样本来拼接同一 Gram，因为交叉项必须对应同一行集合。alpha 列顺序固定，历史样本/权重/归一化冻结。默认不估计截距，sum-loss。

$$
\ell_t(\beta)=(y_t-X_t\beta)^\top W_t(y_t-X_t\beta)
=r_t-2\beta^\top h_t+\beta^\top G_t\beta
$$

$$
G_t=X_t^\top W_tX_t,\quad h_t=X_t^\top W_ty_t,\quad r_t=y_t^\top W_ty_t
$$

训练日期集合 D 内：

$$
L_D(\beta)=\sum_{t\in D}\ell_t(\beta)+\lambda\|\beta\|_2^2
$$

$$
G_D=\sum_{t\in D}G_t,\quad h_D=\sum_{t\in D}h_t,\quad r_D=\sum_{t\in D}r_t
$$

$$
\nabla L_D=2(G_D+\lambda I)\beta-2h_D=0,\quad\boxed{(G_D+\lambda I)\widehat\beta_D=h_D}
$$

G_D 半正定、λ>0 时 G_D+λI 正定，解唯一。在精确算术与相同样本/权重/λ/损失下，这与直接读取原始样本、拼接历史、一次性拟合完全等价。不需要保存或重复计算旧样本；但原数据仍是审计和重建真源。λ只在求解时加入一次，不能每日日贡都加 λI。若使用平均加权损失 SSE/s_D+λ‖β‖²，正规方程为 (G_D+λs_D I)β=h_D；不是本案主口径。

## 2.1 使用增广 Gram 保存所有必要统计量

令 Z_t=\[X_t,1,y_t\]；J_t=Z_tᵀW_tZ_t。

$$
J_t=\begin{bmatrix}G_t&p_t&h_t\\p_t^\top&s_t&q_t\\h_t^\top&q_t&r_t\end{bmatrix},
\qquad p_t=X_t^\top W_t\mathbf1,\ s_t=\sum_iw_{ti},\ q_t=\sum_iw_{ti}y_{ti}.
$$

J_t 的形状恒为 (K+2)×(K+2)，与 N_t、历史天数无关；n_used 必须另存，不能用 s_t 代替。常数行列保留一阶矩和权重总量，不代表估计截距。先乘 sqrt(w) 再使用 BLAS：

```py
Z = np.column_stack([X[mask], np.ones(mask.sum()), y[mask]])
Z *= np.sqrt(w[mask])[:, None]
J = Z.T @ Z
```

保存列顺序为固定 alpha 名单、常数 1、label。可以在同一输入规格下共享 J 给不同 λ，不用重新生成统计量。

## 2.2 证明按天加法等价于全部样本拼接

设 $\widetilde Z_t=W_t^{1/2}Z_t$。两天拼接增加的是行而不是列：

$$
\begin{bmatrix}\widetilde Z_1\\\widetilde Z_2\end{bmatrix}^{\top}\begin{bmatrix}\widetilde Z_1\\\widetilde Z_2\end{bmatrix}
=\widetilde Z_1^\top\widetilde Z_1+\widetilde Z_2^\top\widetilde Z_2=J_1+J_2
$$

因此任意 D 有 $J_D=\sum_{t\in D}J_t$。日贡献之间没有跨日期样本交叉项，但每一天所有特征交叉项仍完整保留，非对角 Gram 不能丢弃。

# 3. Expanding / Rolling：从不断拼接数据到状态队列

维护当前窗口日期队列 Q、累积矩阵 S：

$$
S=\sum_{(t,J_t)\in Q}J_t
$$

e 为当前允许进入训练的最后一个成熟样本数据日，不是今日使用日。

Expanding：T0 固定，

$$
S_{e+1}=S_e+J_{e+1}
$$

如果季度之间推进多个日，累加所有新成熟贡献（上季度最后六天中已经成熟的也补入），不重算旧日期。

Rolling(L)：

$$
S_{e+1}=S_e+J_{e+1}-J_{e-L+1}
$$

逻辑 FIFO：新成熟日入队；超过窗口左边界最早日期出队；在重训锚点再从完整 S 提取 G,h 重新求解 β。不能从旧 β 直接减去某日系数。若跳过重训锚点或一次推进多个日期，按实际集合差：

$$
\operatorname{enter}=D_{\mathrm{new}}\setminus D_{\mathrm{old}},\quad
\operatorname{leave}=D_{\mathrm{old}}\setminus D_{\mathrm{new}}
$$

$$
\boxed{S_{\mathrm{new}}=S_{\mathrm{old}}+\sum_{t\in\mathrm{enter}}J_t-\sum_{t\in\mathrm{leave}}J_t}
$$

必须使用原先计入 S 的同版本 J（非今天的最新修订版）。窗口变动不保证只是固定长度简单 FIFO，集合校验必须准确；固定日历窗口即便某日没有有效样本也保留日历位置，并记录 explicit empty/excluded 状态，不能改为最近 L 个有样本日。未成熟/损坏/应存在却缺数据不是空贡献：按政策暂缓拟合或触发 fallback，不得假装为合法零贡献。

## 3.1 完整数值算例

两个交易日、两只股票、两个 Alpha，λ=1。

$$
X_1=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad y_1=(1,2)^\top,\quad W_1=\operatorname{diag}(1,2)
$$

$$
X_2=\begin{bmatrix}1&1\\2&1\end{bmatrix},\quad y_2=(3,4)^\top,\quad W_2=I
$$

$$
G_1=\begin{bmatrix}1&0\\0&2\end{bmatrix},\ h_1=(1,4)^\top,\ r_1=9,\ s_1=3
$$

$$
G_2=\begin{bmatrix}5&3\\3&2\end{bmatrix},\ h_2=(11,7)^\top,\ r_2=25,\ s_2=2
$$

Expanding 两天：

$$
S=J_1+J_2=\begin{bmatrix}6&3&4&12\\3&4&4&11\\4&4&5&12\\12&11&12&34\end{bmatrix}
$$

$$
\begin{bmatrix}7&3\\3&5\end{bmatrix}\widehat\beta=\begin{bmatrix}12\\11\end{bmatrix},\quad
\widehat\beta=(27/26,41/26)^\top
$$

Rolling(L=1)，移除 J₁：

$$
S=J_1+J_2-J_1=J_2,\quad
\begin{bmatrix}6&3\\3&3\end{bmatrix}\widehat\beta_{\mathrm{roll}}=(11,7)^\top,\quad
\widehat\beta_{\mathrm{roll}}=(4/3,1)^\top
$$

Expanding model 推理 x=(2,-1)，输出 0.5。n_used=4 而总权重 s=5，不能混淆。在单元测试中全部验证。

# 4. 时间契约：从 L1 数据到 L2 / L3

## 4.1 强制 use_day、sample_data_day、label maturity 映射

L1 产物以使用日 DI 组织：

$$
b(d)=\operatorname{prev_td}(d,1),\quad f_s(d)=\operatorname{prev_td}(b(d),\operatorname{shift}_s).
$$

对 L2 预测，DI=d 当日只读取已经过一次 alpha_offset 和各源 shift 的 L1(use_day=d) 且合法提交的 Alpha。L3 同样消费 L2(use_day=d)，不重复回拨。训练特征的原 sample_data_day=t 应在历史 L1 的 lineage 中明示，原旧体系以数据日 t 存训练样本、使用日 next_td(t) 消费；迁移后统一按 sample_data_day=t 键化训练贡献，L1 特征从 use_day=next_td(t) 当时已可见版本取得。不要直接按文件名把 use_day 当成样本数据日。

旧合同：季度末信息截止数据日 c，模型计划下一交易日 a 生效；5d label 总成熟间隔 gap=6 个交易日：

$$
a=\operatorname{next_td}(c),\qquad e=\operatorname{prev_td}(c,6)
$$

在 DI=a 早晨，c=prev_td(a,1)，不再把同一 alpha_offset 重复应用到 L1 产物。gap 与 alpha_offset 是两个不同层级的约束。固定 e 只是额外日期下界，逐条 label 仍要 label_available_time ≤ 真实 fit cutoff，并基于明确的 label_start/end 避免前视，明确 embargo 定义（6 日成熟间隔不是自动再加六日；若另有独立 embargo，按实际配置单独施加）。如果真实 Label 是以 use_day 为起点定义，则先转换成同一 sample basis 并据 label_end/available_time 校验，不能硬套日期。

前 512 交易日为暖机；首个合格季度末开始 refit，启动期不发布本模型的伪 OOS 分数。expanding 从 T0 到 e；rolling(L) 从 prev_td(e,L-1) 到 e。历史样本标签未成熟不生成可消费的 J_t；迟到标签由明确提交版本和截止决定。

例：上一季度 c=600,e=594，本季度 c=663,e=657，补入 595–657；658–663 仍暂缓。不要遗漏上季度未成熟、此次已成熟的六天。

## 4.2 Alpha fallback 与 fit 状态隔离

若 L1 某个 required source date 在其应存在最新数据上缺失，则 L1 整条 Alpha fallback；L2 与 L3 对 required degraded parent 默认传播自己上一合法产物，禁止混合不同 effective DI 的新分数。输出标识 requested_di、resolved_di、origin use_day、model_id、fallback_depth、原因。

日贡准备可以独立使用真实已成熟历史输入，但不可因为 L1/L2 预测 fallback 而重复计入前日样本。MVP 中将 fallback 观测排除训练或明确政策后另开系列；对于 intentionally excluded 的日，保留交易日而不重新定义 rolling window。当天 refit 遇到应存在但缺失的必要 label/weight/feature 或任何未完成上游，候选模型不发布、checkpoint 不冒充成功；严格 fallback 当日整条 L2 输出。旧 model pin 仍保留以审计/恢复。迟到拟合正常完成后，需要明确实际生效日再发布 fresh，而不是回写旧已服务预测。普通非 refit 日 infer 不读 label 或训练权重，不能因未来 label 尚未成熟而误触发 fallback。

# 5. 从 LongTable 到日级 Gram 的数据与执行架构

```mermaid
flowchart TD
 A["Raw Daily Parquet + DI shift"] --> B["L1 Alpha LongTable, use_day"]
 B --> C["Mature sample resolver: data_day, PIT, mask"]
 D["5d Label + fixed dvwgt"] --> C
 C --> E["Daily Shared Alignment + Dense X/y/w"]
 E --> F["Daily Jₜ / n_used in Parquet"]
 F --> G["Dask: independent date blocks"]
 G --> H["Canonical month-block + window reduce"]
 H --> I["fit: Cholesky/verified solve"]
 I --> J["Coefficient Parquet + committed model pin"]
 B --> K["infer: same DI L1 + pinned β"]
 J --> K
 K --> L["L2 use_day LongTable"]
 L --> M["L3 final combination"]
```

每个样本日按固定 id 排序、以声明的训练 Universe 为锚点，一次性读取所有 L1 feature group。用 Exact Gather Map 对齐各源、label 和 weight；若同一个文件含多个 alpha，Map 构建一次。转换为 float64 Dense Block，不物化整个 10 年面板。训练行 mask=业务有效股票∩所有必需特征有限∩label 有效且成熟∩w>0∩fallback policy。任何源发起多次 Join 都应可在 profiler 中发现。不同训练 universe、mask/feature set、label 或权重会改变日贡身份。

推理仅需要当日各 L1 Alpha 与实际已生效 β，不需要 Label、Weight、Gram 或 fit。缺失 feature 行保持 null；missing entire required parent 按时间契约整体 fallback，而不是逐列填零。

## 5.1 Parquet schema

```txt
lake/
  raw/{market,alternative}/date=.../*.parquet
  alpha/l1/{group}/date=<use_day>/*.parquet
  label/<label_spec>/date=<sample_data_day>/*.parquet
  weight/<weight_spec>/date=<sample_data_day>/*.parquet
  ridge/<series>/daily_stats/
  ridge/<series>/month_blocks/
  ridge/<series>/checkpoint/
  ridge/<series>/coef/
  ridge/<series>/pins/
  alpha/l2/{group}/date=<use_day>/*.parquet
  alpha/l3/{group}/date=<use_day>/*.parquet
  manifest/
```

| Asset | 最小字段与语义 |
| --- | --- |
| daily_stats | sample_data_day, contribution_id, source_snapshot_ref, n_used, j_flat fixed_size_list\<float64,(K+2)\^2>，可用时间与版本；每个已冻结输入日一份 |
| month_blocks | month, block_id, ordered daily contribution refs, n_used, j_flat, reduction_rule；可重建加速层 |
| checkpoint | checkpoint_id, start_date, end_date, ordered date/contribution refs, n_used, j_flat, input_version, reduction_version，状态 |
| coef | model_id, ordered alpha list id, coef float64\[K\], intercept=0, λ, loss_norm=sum, checkpoint_id, train cutoff/from/to, solve report |
| pins | actual_effective_use_day, model_id, feature_spec, actual_publish_time, valid range |
| l2/l3 output | use_day, instrument_id, value(s); manifest 绑定实际 input refs、model_id、fallback reason |

每个日贡献使用独立不可变版本；J 按 C order 展开完整矩阵，不展开成 (i,j,value) 长表；首版完整 J，后续可以对称上三角优化并升级 schema。对已有每日逻辑分区的物理小文件，关闭月份后可进行 compaction，manifest 切换引用，绝不能让日文件与月 pack 中同一天同时被计数。所有缓存是派生资产不是历史真源。

```py
J = j_flat.reshape(K+2, K+2)
G = J[:K,:K]
h = J[:K, K+1]
weight_sum = J[K,K]
label_square = J[K+1,K+1]
```

本地实现（`quant_engine/models/ridge/` 与共享训练生命周期 `quant_engine/lifecycle/`）：上述资产均为 `OutputStore` 的不可变 artifact（receipts.jsonl 为唯一可见性），kind 分别为 `ridge_daily_stats`（键 `<sample_data_day>:label=<rev>:weight=<rev>`，`j_flat` 完整 C order）、`ridge_month_pack`（month_blocks）、`ridge_checkpoint`、`ridge_model`（coef）、`ridge_pin` 与 `ridge_fit_attempt`（每次拟合尝试的 FIT/BLOCKED 记录，最后提交，作为提交标记）。L2/L3 为普通 LongTable 输出，receipt 的 `model_ref` 记录实际使用的 model_id。

版本契约需包括实际来源、样本轴、mask、标准化、固定特征顺序、weight/label specification 与成熟策略、float64/数值版本。不要根据只有日期的同名路径盲目复用已修订的数据。身份由不可变 manifests / revision IDs 管理，可选可验证摘要；不要求把昂贵的历史全部内容重新 hash 才能运行每日增量。

# 6. Fit / Infer API 及 Planner

```py
def prepare_day(sample_data_day, series_id, snapshot, cutoff):
    # maturity resolver + source checks + alignment + frozen common mask
    X, y, w, mask = read_mature_aligned_inputs(
        sample_data_day, series_id, snapshot, cutoff)
    Z = np.column_stack((X[mask], np.ones(mask.sum()), y[mask]))
    Z *= np.sqrt(w[mask])[:, None]
    return commit_daily_stats(Z.T @ Z, int(mask.sum()), ...)
```

```py
def fit(series_id, anchor, input_snapshot_id, request_id):
    # c/e 由样本时钟、gap=6、真实可用时间、交易日历确定
    window = resolve_train_window(anchor, series_id, input_snapshot_id)
    if not all_required_mature_inputs_ready(window):
        return failed_fit_without_publish(...)
    # prepare 缺失日，复用仍合法的已提交 daily stats
    previous, entering, leaving = resolve_delta(window)
    S = previous.S + sum_daily(entering) - sum_daily(leaving)
    # 正式提交前以固定自然月块及边界残日重新归约
    S_canonical = canonical_reduce(window)
    validate_equivalent(S, S_canonical)
    G, h = S_canonical[:K, :K], S_canonical[:K, K+1]
    beta = solve_spd_checked(G + lam*np.eye(K), h)
    return commit_candidate_model_and_checkpoint(beta, S_canonical, ...)
```

```py
def infer(pin_id, use_day, feature_snapshot_id, request_id):
    model = load_committed_pinned_model(pin_id, use_day)
    X, ids, mask = align_l1_same_use_day(
        use_day, model.ordered_features, feature_snapshot_id)
    pred = np.full(len(ids), np.nan)
    pred[mask] = X[mask] @ model.beta
    return stage_l2_output(use_day, ids, pred, model_id=model.id)
```

这里的 infer 外层统一处理 LT-002 fallback 与 PIT preflight，禁止 infer 触发训练、再次 shift 或无条件加载 latest model。fit 是候选产物的提交；发布 pin 独立且必须按实际生效时间控制，拟合完成并不自动意味着上线。

Dask 以日期块并行 prepare 日贡献（例如 20–60 日一个 Task，每天内部共享 scan）。独立矩阵相加支持 Map/Reduce；月块按照固定日期升序归约、块间按日期排序。季度 fit 依赖完整合法窗口及固定 reducer；infer 在对应模型 pin 生效范围内以时间分片并行。模型状态只在合法锚点变更。避免每个 Worker 直接争抢 manifest；worker 写 staging，driver 治理可见性。

Full / Incremental 数学相同：S 可增减，正式发布 canonical reduction 固定日/月块顺序，保证物理分片不同不会改变数学输入。必要时校验增减状态漂移、symmetric/PSD 性质、正则后正定、求解 residual；失败重建 canonical，不得将不合法 Gram 静默修复为另一个目标。严格生产逐位一致需同一环境、固定归约和线程/内核，旧 Ridge 研究契约仅为数值容差；两类测试结果要分开报告。

# 7. Mocking Data：可在用户设备开发的实验规格

所有输入来自本机模拟，不访问内部数据/生产服务。固定 seed=261218 与日期 seed sequence，使 Dask 分片变化时生成相同日数据。模拟数据应覆盖多个 L1 source/group、自身不同股票 Coverage、稀疏状态、时间依赖、历史修订和 fallback。

```yaml
experiment:
  seed: 261218
  profiles:
    tiny: {days: 12, n: 6, k: 3, rolling_L: 4, warmup: 4}
    dev: {days: 760, n: 64, k: 20, rolling_L: 252, warmup: 512}
    realistic: {days: 2520, n: 3000, k: 100, rolling_L: 512, warmup: 512}
  k_sensitivity: [50, 100, 200]
  label_horizon: 5
  maturity_gap: 6
  refit_rule: calendar_quarter_end
  penalty: [0.1, 1, 10]
  loss_norm: sum
  fit_intercept: false
  coverage: [1.0, 0.99, 0.8, 0.5]
  modes: [expanding, rolling]
  workers: [1, 4, 8, 16]
  shard_days: [20, 60]
```

tiny profile 允许缩短 gap 与 refit 节奏以快速演示 FIFO（显式不同 series_id）；标准业务 profile 保留 gap=6/暖机512/季度重拟合。避免一次生成全部 10 年面板，逐日 streaming。固定随机真系数 β₀，y_t=X_tβ₀+ε_t（或可选 5 日模拟收益聚合），这是合成未来标签、不是实际金融预测结果；标签需按 t+6 可用日存储/提交，禁止提前被 fit 读取。w 可使用正值 lognormal 模拟 dvwgt 并冻结，加入零权重、不同跨度与异常负权重 case。

核心 generator 草案（实现者需接入 Parquet writer 和 LT-002 Manifest，代码不是已运行实验）：

```py
import numpy as np
import polars as pl

def make_sample(day_idx, n=3000, k=100, seed=261218,
                coverage=.99):
    rng = np.random.default_rng(np.random.SeedSequence([seed, day_idx]))
    beta_rng = np.random.default_rng(seed+1)
    beta_true = beta_rng.normal(size=k)/np.sqrt(k)
    ids = np.sort(rng.choice(np.arange(n*3), n, replace=False))
    x = rng.normal(size=(n,k))
    if k > 2:
        x[:,2] = .5*x[:,1] + np.sqrt(.75)*x[:,2]
    y = x @ beta_true + rng.normal(0,.3,n)
    w = np.exp(rng.normal(0,.6,n))
    # heterogeneous coverage per feature group, not same for all columns
    for j in range(0,k,10):
        keep=rng.random(n)<coverage
        x[~keep,j:j+10]=np.nan
    permutation = rng.permutation(n)
    return ids[permutation], x[permutation], y[permutation], w[permutation]

# 物理写入：raw feature group at data_day=t;
# L1 evaluated use_day=next_td(t), each source uses its declared DI shift;
# label(sample_data_day=t) available_at=calendar cutoff(t+6).
# receipt/ref registry 必须表示真实成熟，不能让早生成文件提前可见。
```

关键：上述示例仅给出单日 mock 生成器。实际实验应对源分别写 Parquet，L1 真正通过 ctx+offset+resolver 产生，训练 reference 读最终冻结的 L1、已成熟 labels 和 weight，不直接偷用生成时的原始 X（各源可能已 shift 或缺失）；否则会跳过本实验的核心。

特殊 scenario：

- 股票 ID 变化、IPO/退出、不同特征 Coverage、乱序/重复主键。
- 一个上游 source_file_day 缺失，整个 L1 fallback；继续 L2/L3 fallback。连续两天、恢复、新上市覆盖。
- label 文件晚到、修订后才发布、gap 跨季。
- 模型 fit anchor 缺失而后迟到；旧 pin 不被冒充为新模型。
- 已冻结日贡献被新版本替代，旧模型保留。不同 λ 共享相同 J，旧 fit 输入不得默默混新版本。
- w=0、负、极小/极大；近线性相关及常量特征；λ>0，残差/稳定性失败则隔离。
- 窗口重叠、非重叠、跳过 refit、cold rebuild、重启、重复提交、中途崩溃。
- 新 DI 当天的 Raw 数据或 future label 进行扰动，历史预测、Gram 和 pin 必须不变。

# 8. 独立 Reference 与检查

基线独立地读取训练窗口内每一日的冻结输入、验证样本/权重/filter 不变，拼接原始加权设计与 λ 罚项，对增广最小二乘执行 SVD/QR，而不是由缓存 Gram 生成另一个相同求解器。

```py
def reference_ridge(X, y, w, lam):
    mask = (np.isfinite(X).all(axis=1) & np.isfinite(y)
            & np.isfinite(w) & (w>0))
    s = np.sqrt(w[mask])
    A = X[mask] * s[:,None]
    b = y[mask] * s
    aug_A = np.vstack([A, np.sqrt(lam)*np.eye(X.shape[1])])
    aug_b = np.r_[b, np.zeros(X.shape[1])]
    return np.linalg.lstsq(aug_A, aug_b, rcond=None)[0]
```

MVP 初始工程容差参考旧设计：J 全窗比较 atol=1e-8, rtol=1e-10；β 原样本独立参考 atol=1e-9, rtol=1e-9；regularized 方程残差 \|\|(G+λI)β−h\|\|₂/max(\|\|h\|\|₂,1)≤1e-10。large scale 应记录尺度归一化相对误差、condition number 与绝对误差预算，不可为过门槛临时放宽。近病态用高精度参考/更稳定方法，独立数值验证。严格 production numerical exact 不用容差冒充 bitwise。输出预测、mask、日期和模型 lineage 同样验收。

| ID | 验收 |
| --- | --- |
| R01 | 两日手算例：G,h,r,s,n,expanding β、rolling β、infer 0.5 全部正确 |
| R02 | 日 J 对冻结同一有效行的原始 WLS loss/Gram |
| R03 | Full direct WLS vs Cached Ridge：三种 λ、一致的样本和权重 |
| R04 | expanding enter/leave、首季之后回补未成熟六日、不重复 |
| R05 | rolling(L) FIFO、越窗、跳锚点；n_used 和日期集合 |
| R06 | 真正 label maturity + DI shift + gap=6 边界，future perturbation |
| R07 | same-use-day L1→L2→L3，alpha_offset 不重复；infer 不读 labels/w/Gram |
| R08 | required source/fallback 连续缺失恢复，绝不重复计日贡；整条输出 fallback |
| R09 | model candidate 与 pin 分离，未完成拟合不能发布；历史回放 as-served |
| R10 | version change、不同 feature order/weight/λ，旧贡献不能混加；λ 合法共享 |
| R11 | warm/cold、full/stepper、随机 Dask 分块 1/4/8 workers、重启 |
| R12 | Parquet roundtrip、compaction、不重复计入、失败重试与幂等 |
| R13 | 不同 mask、零权重、负权重、共线、数值稳定性与缺失政策 |
| R14 | 诊断分项：训练日期数、实际行数、weights sum、daily cache hit、source scan count、inference latency |

# 9. 性能模型与实验预期

先计算一次日贡，后续仅合并状态。

| 阶段 | 数值成本 | 读取 |
| --- | --- | --- |
| daily prepare | O(NK²) | 当日 O(NK) 特征、label、weight |
| Δ 个新成熟日 | O(ΔNK²) | 仅缺失原数据日 |
| 更新 d 日窗口 | O(dK²) | 进入/离开的日贡献 |
| canonical reduce | O((B+b)K²) | 月块 B 与边界残日 b |
| solve | O(K³) | 一份窗口 Gram |
| infer | O(NK) | 当日 L1 和 K 个系数 |

朴素重训 Q 次：

$$
C_{\mathrm{naive}}=O(NK^2\sum_{q=1}^Q T_q+QK^3)
$$

缓存 U 个唯一日期：

$$
C_{\mathrm{cached}}=O(UNK^2+K^2\sum_{q=1}^Q(B_q+b_q)+QK^3)
$$

10 年简化 2520 日，每季 63 日、暖机 512，首个季度 cutoff c=567，最后 c=2520，32 次 fit；gap=6 后 e=561,624,…,2514。历史原始单日 Gram 构建朴素次数为 (561+2514)×32/2=49,200，缓存 U=2514。历史原始交叉乘积与输入扫描工作量约减少 19.57 倍，但不等于端到端耗时加速 19.57 倍。rolling(L) 朴素 QL 对实际窗口并集 U，不能套用 expanding 倍数。

| 数值载荷（未压缩） | K=50 | K=100 |
| --- | --- | --- |
| 单日 X float32 | 0.60 MB | 1.20 MB |
| 2520 日 X float32 | 1.512 GB | 3.024 GB |
| 单日完整 J float64 | 21,632 bytes | 83,232 bytes |
| 2520 日日级 J | 54.51 MB | 209.74 MB |
| X / J 载荷比 | 27.7× | 14.4× |
| 120 月块 | 2.60 MB | 9.99 MB |
| 32 checkpoint | 0.69 MB | 2.66 MB |
| 32 模型 β | 12.8 KB | 25.6 KB |

K=100，63 个日贡献载荷约 5.24 MB，63 日 float32 X 约 75.6 MB；warm-fit 实际无历史原始样本重读。10 年 canonical 月块约 10 MB 加边界残日。N=3000 K=100 时 float64 X 2.4MB、加权增广 Z 约 2.45MB、J 约 0.083MB。RSS 还包含解码/对齐/筛选副本和 BLAS 工作区，worker 数增加可能乘 P；朴素流式也能控制内存，缓存独立优势是避免历史重复扫描。缓存加层不意味着可以删除原数据。

以前讨论的性能目标：已有 warm cache 的季度 expanding merge \<0.5s、Ridge solve \<50ms（历史设计目标，不是本次实测 SLA）；本地应分开测 cold prepare（原始 I/O、对齐、Gram）、warm update/merge、solve、infer、publish。禁止承诺相同绝对时间，设备硬件、BLAS、Parquet 小文件、实际 Coverage 与数值验证都会影响耗时。

Benchmark 对照：

| 路径 | 目的 |
| --- | --- |
| R0 | 每个 refit 重新从冻结原始 Parquet 构造 X/y/w、reference Ridge |
| R1 | 每个 refit 流式计算全窗 Gram（原始读取重复） |
| R2 | Daily J + canonical assemble |
| R3 | Incremental enter/leave + canonical month blocks + fit/infer |
| R4 | R3 + Dask date shards |

报告 1/4/8/16 worker、K=50/100/200、expanding 与 rolling、cold/warm、fallback scenario。计时多次，P50/P95 和几何平均速度比；不能仅汇报最快条目。指标：raw_day_reads, parquet_open_count, raw_bytes, stats_bytes, align_ms, gram_ms, merge_ms, canonical_ms, solve_ms, infer_ms, write_ms, wall_ms, peak_rss, n_used, window_dates, enter/leave_count, cache_hit, model_effective_use_day, fallback_count, beta_norm_error, prediction_error, parity_pass。

# 10. Local开发任务清单与交付物

```txt
lab/
  mock/generate_daily.py
  mock/fault_injection.py
  temporal.py           # shared LT-002
  alignment.py          # shared LT-TC01
  l1_pipeline.py
  ridge/
    daily_stats.py
    window_state.py
    fit.py
    infer.py
    model_pin.py
  l3_combine.py
  reference_ridge.py
  tests/
    test_time_contract.py
    test_daily_stats.py
    test_window_fifo.py
    test_fit_infer.py
    test_full_incremental.py
  bench.py              # 实际: quant_engine/eval/ridge/bench.py
  results/
    correctness.csv
    timings.csv
    checkpoints/
    run_manifest.json
```

MVP 顺序：

- [ ] 先做两日手算、每日矩阵加和及独立原始 Ridge 对照。
- [ ] 接入 LongTable/Parquet 和 L1 use_day 契约、shift 与缺失注入。
- [ ] 实现 J_t、checkpoint、immutable model 与 pin。
- [ ] 实现 expanding 与 rolling、gap 与暖机、季度 refit、same-use-day L2 infer。
- [ ] L3 汇聚，并对 degraded parent/fallback 验证完整性。
- [ ] full vs incremental / restart / random shard / future perturbation 全部通过。
- [ ] 测量 cold/warm 与 Dask，扩大到 3000×100。
- [ ] 生成完整诊断结果；实际定量结论及 SLA 后续填写，不把理论预期写成实测。

示例命令（同一 CLI，参数全部来自 `configs/ridge/<profile>.yaml`）：

```bash
python -m quant_engine ridge fit -c configs/ridge/tiny.yaml      # L1 + daily J_t + fits/pins (fixture generated if absent)
python -m quant_engine ridge infer -c configs/ridge/tiny.yaml    # L2 + L3 only: no label / weight / Gram reads
python -m quant_engine ridge run -c configs/ridge/tiny.yaml      # run.mode: full | incremental | sharded
python -m quant_engine pipeline -c configs/pipeline/tiny.yaml    # Barra + Ridge L1 -> L2 -> L3 on one Engine
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml   # 全部必选项，含 R01..R14
python -m quant_engine.acceptance --case ridge --profile tiny    # 仅 Ridge 案例 R01..R14 + timings -> results/ridge/tiny/
```

上面的 lab/ 目录树是规划草案；实际模块为 `quant_engine/models/ridge/{kernel,series,lab,config}.py`、共享的 refit 时钟 / 样本资格 / pin 与执行顺序 `quant_engine/lifecycle/{schedule,training,serving,execution}.py`，以及评估 `quant_engine/eval/ridge/{bench,sweep,acceptance}.py`；测试为 `tests/ridge/`（独立 oracle `tests/ridge/oracle.py` 只用 `reference/oracles.py` 与手算日期索引）。realistic 规模的实测与停留原因见 results/REPORT.md（S4）。

参考旧笔记中已存在的 200 维、32 只股票、638 合成日 FIFO 演示通过（512 初始、每季度推进 63 日），并不构成本新 LongTable 系统的实测证明。该示例可复用做离线数学参考；本案必须实际接入 PIT 源版本、DI shift、fallback、L1→L2→L3 依赖、正规化状态、pin 与端到端 Parquet I/O。用户设备上的开发验收结果应另写回本数据库，严禁直接标记为已验收。
