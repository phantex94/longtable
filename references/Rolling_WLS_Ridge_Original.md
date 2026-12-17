# 05｜Rolling WLS Ridge｜可加 Gram、Parquet 状态与 fit／infer 双入口

> 旧参考原文离线转存；最新 LT-002 与 LT-TC02 对应用日、fallback、版本、验证的规定优先。历史结果非本包实测。

# 一、任务场景与计算瓶颈

研究数据覆盖约 10 年、每日约 3000 只股票，输入包含 50–100 个已标准化 alpha、一个 5 日收益标签，以及外部给定的样本权重。各输入按日保存为窄表，经交易日、证券索引与因子顺序对齐后，每天得到特征矩阵 X_t、标签向量 y_t 和权重向量 w_t。

- **任务输入**：每日 alpha、label 与 sample_weight，以及固定的训练窗口、重训日程和 Ridge 参数。
- **任务输出**：每个重训锚点的因子回归系数 β，以及每日各股票的预测分数 X_tβ。

模型采用不带截距的 WLS Ridge。参与合成的 alpha 名单及顺序固定，标准化已完成，历史样本与外部权重冻结。基线从固定起点 T0 开始 expanding，每季度末重新拟合一次，季度内系数保持不变；若采用固定长度 rolling，则另行声明窗口长度 L。

10 年数据约包含 756 万条股票日样本。若每季度重新读取全部历史，再计算 XᵀWX 和 XᵀWy，同一批旧样本会被反复读取、对齐和计算。训练窗口不断扩大，但旧样本对目标函数的贡献并未改变。

**本方案将历史样本压缩为日级 Gram 统计量并持久化：每个日期只计算一次，窗口推进时增加新日期、移出过期日期；fit 从当前完整窗口的统计量重新求解系数，infer 加载冻结系数完成当日矩阵乘法。** 日贡献、窗口快照、模型系数与预测结果均采用 Parquet 保存。

样本权重 w 与因子系数 β 具有不同含义：前者决定每条训练样本对损失的贡献，后者由回归估计得到。它们均不直接表示股票资金仓位。

# 二、数学原理与完整数值算例

要避免 expanding 每次重读全部历史，需要证明两件事：**一天的原始样本能否压缩成一份固定大小的统计量？窗口变动时，能否只对这些统计量做加减，而不改变回归结果？**

下面先从损失函数得到日级 Gram，再把窗口更新写成队列操作。这里的队列元素是“某一天的 Gram 贡献”，不是某一天拟合出的系数。expanding 只在队尾追加；固定长度 rolling 才需要把最早的贡献从队首移出，即 FIFO（先进先出）。

## 2.1 第一步：把一天的样本压缩成二次函数的系数

设第 t 个交易日有 N_t 个有效股票样本、K 个 alpha：

$$
X_t\in\mathbb R^{N_t\times K},\qquad
y_t\in\mathbb R^{N_t},\qquad
W_t=\operatorname{diag}(w_t).
$$

同一天先选定统一的有效样本集合：所有参与 alpha、y、w 均有限，且 w>0。缺失或零权重样本不参与训练，负权重视为输入错误。所有特征列必须使用相同的股票行，特征顺序也必须固定。

当天的加权平方损失是关于 β 的二次函数。把括号展开：

$$
\begin{aligned}
\ell_t(\beta)
&=(y_t-X_t\beta)^\top W_t(y_t-X_t\beta)\\
&=y_t^\top W_ty_t-2\beta^\top X_t^\top W_ty_t
+\beta^\top X_t^\top W_tX_t\beta\\
&=r_t-2\beta^\top h_t+\beta^\top G_t\beta,
\end{aligned}
$$

其中：

$$
G_t=X_t^\top W_tX_t,\qquad
h_t=X_t^\top W_ty_t,\qquad
r_t=y_t^\top W_ty_t.
$$

这一步的关键不是换了一种记号，而是：**无论之后把 β 取成什么值，当天损失都只通过 G_t、h_t、r_t 依赖原始样本。** 因而，对于这项平方损失，保存这三个统计量就足以保留整天样本的贡献；以后换训练窗口，不必重新读取当天的 X/y/w。

现在把训练日期集合 D 中的日损失相加，再加一次 Ridge 惩罚：

$$
\begin{aligned}
L_D(\beta)
&=\sum_{t\in D}\ell_t(\beta)+\lambda\|\beta\|_2^2\\
&=r_D-2\beta^\top h_D+\beta^\top(G_D+\lambda I)\beta,
\end{aligned}
$$

$$
G_D=\sum_{t\in D}G_t,\qquad
h_D=\sum_{t\in D}h_t,\qquad
r_D=\sum_{t\in D}r_t.
$$

对 β 求导并令其为零：

$$
\nabla_\beta L_D=2(G_D+\lambda I)\beta-2h_D=0
\quad\Longrightarrow\quad
\boxed{(G_D+\lambda I)\widehat\beta_D=h_D.}
$$

因为 G_D 半正定、λ>0，所以 G_D+λI 正定，解唯一。**先汇总日统计量再求解，与直接用同一窗口的全部原始样本拟合，得到的是同一个优化问题、同一个解。** r_D 不影响系数，但可用于还原损失。实现中解线性方程，不显式计算矩阵逆。

## 2.2 第二步：证明按日拼接等价于 Gram 相加

为了只维护一份矩阵，实际把上述统计量打包为增广 Gram：

$$
Z_t=[X_t,\mathbf1,y_t],\qquad
J_t=Z_t^\top W_tZ_t
=\begin{bmatrix}
G_t&p_t&h_t\\
p_t^\top&s_t&q_t\\
h_t^\top&q_t&r_t
\end{bmatrix},
$$

$$
p_t=X_t^\top W_t\mathbf1,\qquad
s_t=\sum_iw_{t,i},\qquad
q_t=\sum_iw_{t,i}y_{t,i}.
$$

列顺序固定为“有序 alpha、常数 1、label”，因此 J_t 始终是 (K+2)×(K+2)，不会随当天股票数或历史长度增长。常数行列只用于保留一阶矩与总权重；本文仍不估计截距。有效样本数 n_used 另存，不能用总权重 s_t 代替。

为什么两天的贡献可以直接相加？令加权后的增广数据为：

$$
\widetilde Z_t=W_t^{1/2}Z_t,\qquad
J_t=\widetilde Z_t^\top\widetilde Z_t.
$$

把两天的样本沿行方向接在一起，其 Gram 为：

$$
\begin{aligned}
J_{\{1,2\}}
&=\begin{bmatrix}\widetilde Z_1\\\widetilde Z_2\end{bmatrix}^{\!\top}
\begin{bmatrix}\widetilde Z_1\\\widetilde Z_2\end{bmatrix}\\
&=\begin{bmatrix}\widetilde Z_1^\top&\widetilde Z_2^\top\end{bmatrix}
\begin{bmatrix}\widetilde Z_1\\\widetilde Z_2\end{bmatrix}\\
&=\widetilde Z_1^\top\widetilde Z_1+
\widetilde Z_2^\top\widetilde Z_2=J_1+J_2.
\end{aligned}
$$

这里是**增加样本行，而不是增加特征列**，所以乘积中没有跨日期的交叉项。各 alpha 之间的交叉项仍完整保存在 G_t 中，并没有被忽略。

同理，对任意训练日期集合：

$$
\boxed{J_D=\sum_{t\in D}J_t.}
$$

这就是从“历史样本”变成“日级矩阵”的桥梁：**原来要拼接的每一天的数据，现在都可以用一份 J_t 替代；原来的样本拼接，现在变成矩阵相加。**

## 2.3 第三步：把 expanding／rolling 写成 Gram 队列

本小节按交易日顺序编号。e 表示当前允许纳入训练的最后一个成熟样本日，而不是今天的数据日；标签成熟边界在第三节确定。

维护一个按日期从早到晚排列的逻辑队列 Q，以及一份累计矩阵 S。始终要求：

$$
\boxed{S=\sum_{(t,J_t)\in Q}J_t.}
$$

队列记录“当前窗口包含哪些天”，S 则记录“这些天共同构成怎样的回归目标”。有了 S，从中提取 G、h，便能按 2.1 的方程求出当前完整窗口的系数。

### expanding：只追加，不移除

expanding 的起点 T0 固定，训练窗口从 \[T0,e\] 延长到 \[T0,e+1\]。旧窗口的每一天仍然保留，只多了一个新成熟日，因此：

$$
\underbrace{S_{e+1}}_{\text{新窗口}}
=\sum_{t=T_0}^{e+1}J_t
=\underbrace{\sum_{t=T_0}^{e}J_t}_{S_e}+J_{e+1}
=\boxed{S_e+J_{e+1}}.
$$

对应的队列操作就是把 (e+1,J_\{e+1\}) 放到队尾，并执行 S←S+J_\{e+1\}。若两次季度拟合的训练截止日从 e 推进到 e′，就一次补入所有新成熟日：

$$
S_{e'}=S_e+\sum_{t=e+1}^{e'}J_t.
$$

**因此，expanding 并没有被改成固定长度 rolling；它只是从“不断扩大的样本表”改成了“不断累加的 Gram 状态”。** 它可使用同一套队列接口，但没有过期元素需要出队。在线累计只需保留 S 和已处理日期边界，不必把全部历史日矩阵常驻内存；日贡献仍可保存在磁盘中。

### rolling：尾部入队，头部出队

若固定窗口长度为 L，窗口从 \[e−L+1,e\] 推进到 \[e−L+2,e+1\]。新窗口比旧窗口多一天，也少一天：

$$
\begin{aligned}
S_{e+1}
&=\sum_{t=e-L+2}^{e+1}J_t\\
&=\sum_{t=e-L+1}^{e}J_t+J_{e+1}-J_{e-L+1}\\
&=\boxed{S_e+J_{e+1}-J_{e-L+1}}.
\end{aligned}
$$

对应的操作是：

1. **入队**：把新成熟日放到队尾，S 加上它的 J。
2. **出队**：把超过窗口左边界的最早日期从队首取出，S 减去它的 J。
3. **求解**：在重训锚点，从更新后的 S 提取 G、h，重新求解 β。

最早进入窗口的日期也最早过期，所以自然得到 FIFO。队列可以只保存日期与持久化日贡献的引用，但出队时必须能够读到原先计入 S 的那一份 J。

### 为什么入队、出队后仍与全量拟合等价

初始化时令 S 等于队列内所有 J 的和。不论之后做多少次操作：入队一个 J，队列的总和与 S 都增加同一个 J；出队一个 J，两者又都减去同一个 J。因此，上面的等式在每次更新后都成立。

结合前两步，就得到完整证明链：

$$
\boxed{\text{队列中的训练日期}=D}
\quad\Longrightarrow\quad
S=\sum_{t\in D}J_t=J_D
\quad\Longrightarrow\quad
\widehat\beta_{\mathrm{queue}}=\widehat\beta_{\mathrm{full}}.
$$

若一次推进多个日期，或跳过了重训锚点，统一按新旧日期集合的差更新：

$$
\mathrm{enter}=D_{\mathrm{new}}\setminus D_{\mathrm{old}},\qquad
\mathrm{leave}=D_{\mathrm{old}}\setminus D_{\mathrm{new}},
$$

$$
\boxed{S_{\mathrm{new}}=S_{\mathrm{old}}
+\sum_{t\in\mathrm{enter}}J_t
-\sum_{t\in\mathrm{leave}}J_t.}
$$

expanding 的 leave 为空；连续向前推进的固定窗则从队首移除 leave。窗口完全更换时也以日期集合为准，不能只凭队列长度猜测要删除哪些天。

需要保持三个边界：

- **复用的是统计量，不是旧系数。** 每次 fit 仍对当前完整窗口求解；β 不是日系数的和，也不能从旧 β 中减去某天的“系数”。统计量可逐日准备，模型仍只按既定季度日程重训。
- **旧日贡献必须固定。** 特征顺序、预处理、权重和有效样本集合不变，旧 J 才能直接复用。若重设历史权重、重新标准化或修订输入，应生成匹配的新版本。
- **λ 只在求解时加一次。** 不能把 λI 写进每日 Gram，否则窗口有多少天就会重复惩罚多少次。本文用 sum-loss；若改用 SSE/s_D+λ‖β‖²，应求解 (G_D+λs_DI)β=h_D，其中 s_D 为窗口总权重。

以上是实数运算下的精确等价。浮点加减的不同顺序可能带来微小差异，按声明的绝对、相对容差验收，不要求逐位相同；正式提交前仍按第三节的固定顺序重新归约小型统计量。

## 2.4 完整数值算例：同一份日贡献如何入队、出队

设两个交易日，每天两只股票、两个 alpha，λ=1，不带截距。输入为：

$$
X_1=\begin{bmatrix}1&0\\0&1\end{bmatrix},\quad
y_1=\begin{bmatrix}1\\2\end{bmatrix},\quad
W_1=\begin{bmatrix}1&0\\0&2\end{bmatrix},
$$

$$
X_2=\begin{bmatrix}1&1\\2&1\end{bmatrix},\quad
y_2=\begin{bmatrix}3\\4\end{bmatrix},\quad W_2=I.
$$

**第一步：各计算一次日贡献**

$$
G_1=\begin{bmatrix}1&0\\0&2\end{bmatrix},\quad
h_1=\begin{bmatrix}1\\4\end{bmatrix},\quad r_1=9,\quad s_1=3,
$$

$$
G_2=\begin{bmatrix}5&3\\3&2\end{bmatrix},\quad
h_2=\begin{bmatrix}11\\7\end{bmatrix},\quad r_2=25,\quad s_2=2.
$$

这些数值分别存入 J₁、J₂，之后不再重读当天样本来计算它们。

**第二步：expanding 把第二天追加到队尾**

队列从 \[J₁\] 变成 \[J₁,J₂\]，累计矩阵从 J₁ 变成：

$$
S=J_1+J_2=
\begin{bmatrix}
6&3&4&12\\
3&4&4&11\\
4&4&5&12\\
12&11&12&34
\end{bmatrix}.
$$

左上 2×2 是 G，最右列前两个元素是 h，第三个对角元素是总权重 5，右下角是标签加权平方和 34。有效样本数 n_used=4，与总权重 5 不同。

从 S 提取 G、h，再加一次 λI：

$$
\begin{bmatrix}7&3\\3&5\end{bmatrix}\widehat\beta
=\begin{bmatrix}12\\11\end{bmatrix}
\quad\Longrightarrow\quad
\widehat\beta=\begin{bmatrix}27/26\\41/26\end{bmatrix}.
$$

这就是直接合并两天原始样本后拟合的系数，但第一天的交叉乘积没有重算。

**第三步：对照 rolling 的 FIFO 出队**

若另一个模型采用 L=1 的单日 rolling，第一天队列同样为 \[J₁\]。推进到第二天时，先追加 J₂，再把过期的 J₁ 从队首移出：

$$
[J_1]\ \longrightarrow\ [J_1,J_2]\ \longrightarrow\ [J_2],
\qquad S=J_1+J_2-J_1=J_2.
$$

因此直接用 G₂、h₂ 求解：

$$
\begin{bmatrix}6&3\\3&3\end{bmatrix}\widehat\beta_{\mathrm{roll}}
=\begin{bmatrix}11\\7\end{bmatrix}
\quad\Longrightarrow\quad
\widehat\beta_{\mathrm{roll}}=\begin{bmatrix}4/3\\1\end{bmatrix}.
$$

两种窗口复用同一份 J₁、J₂，只是队列保留的日期不同。FIFO 改变的是纳入目标函数的样本贡献，不是直接修改旧系数。

**第四步：加载选定模型完成推理**

若使用第二步的两天 expanding 模型，下一交易日某股票的 alpha 向量为 x=(2,−1)，则：

$$
\boxed{\widehat y=x\widehat\beta
=2\times\frac{27}{26}-\frac{41}{26}=0.5.}
$$

# 三、季度拟合与每日推理的执行方式

## 3.1 启动阶段与标签成熟边界

先观察 512 个交易日，在满启动条件后的首个合格季度末首次拟合。启动期样本属于训练历史，不生成该模型的启动期样本外预测；512 是启动条件，固定窗长度 L 需独立指定。

设季度末信息截止数据日为 c，下一交易日为计划生效日 a。5d label 使用已约定的总成熟间隔 6 个交易日：

$$
a=\operatorname{next_td}(c),\qquad
e=\operatorname{shift_td}(c,-6).
$$

expanding 使用 \[T0,e\]；固定窗使用 \[shift_td(e,−L+1),e\]，是否允许不足 L 日必须在规格中明确。日期位移均使用交易日历，不能用自然日减法。

例如上季度 c=600、e=594，本季度 c=663、e=657，expanding 应增加 595–657。595–600 是上季度尚未成熟、现在可以训练的六天，必须补入；本季度的 658–663 仍然暂缓。输入还须满足 c 对应信息截止时刻的知识时间约束，不能仅凭样本日期选择最新修订版。

## 3.2 fit 入口：汇总完整窗口并保存模型

以下为应用层接口草案。series_id 指向固定的 alpha 顺序、label／w 定义、窗口、日程、λ 和数值规则；input_snapshot_id 指向已解析的 PIT 输入版本：

```py
fit(
    series_id,
    *,
    anchor,
    input_snapshot_id,
    request_id,
) -> FitResult
# 返回：model_id、checkpoint_id、train_fp、solve_report_ref
```

一次 fit 按以下顺序执行：

1. 根据 anchor 计算 c、e 和训练窗口，校验启动条件及输入快照。
2. 读取已提交日贡献；缺失日期读取 X/y/w、对齐股票和因子、筛选共同样本后计算 J_t。
3. 计算 enter／leave，汇总当前窗口，保存不可变 checkpoint。
4. 从汇总矩阵提取 G、h，按固定 λ 重新求解，检查有限值、方程残差与求解状态。
5. 将 β、训练输入指纹和求解报告保存为模型产物，返回 model_id。

日贡献可以在标签成熟后由内部准备任务提前计算，以摊薄季末成本；fit 仍负责补齐缺失贡献。该准备任务不产生新模型，不改变季度重训日程。

fit 保存的是候选模型。经过校验后，由单独的生效记录 pin 明确 model_id、目标和实际生效数据日。拟合迟到时，继续旧模型或暂停必须有明确策略；不能把计划锚点当作已经上线的证明。

## 3.3 infer 入口：读取冻结系数与当日 alpha

```py
infer(
    *,
    pin_id,
    data_day,
    feature_snapshot_id,
    request_id,
) -> InferResult
# 返回：prediction_ref、model_id、input_fp、output_hash
```

infer 先校验 pin 对目标和数据日有效，再加载对应模型。根据模型保存的因子顺序与当日证券索引还原 X_t，计算 X_tβ，保存预测及来源记录。模型列缺失或顺序不兼容时拒绝执行；股票行存在缺失值时按本文策略输出 NaN。

**infer 只读取当日 alpha 和指定模型，不读取 label、样本权重或 Gram，也不触发拟合。** 系数可按模型身份在进程内缓存，同一季度持续复用；进程重启后从同一份 Parquet 恢复。季度末和普通交易日使用相同推理入口，模型切换由实际生效记录决定。

预测首先对应数据日 t。若输出需表达下一交易日可使用的 Alpha，只由发布包装层执行一次日期平移，infer 本身不平移。

## 3.4 全量历史与日常增量

历史预计算可以按日期并行：每个 worker 读取一天的输入，生成一份 J_t；完成后按固定日期顺序归约。单日计算所需内存由 N_t、K 决定，不随历史跨度增长。多进程计算需控制各进程的 BLAS 线程数，避免线程过度竞争。

快速状态可用增减法推进。为使正式模型不依赖推进路径，提交前按固定自然月块及窗口边界残日重新归约：块内日期升序，块间按日期排序，边界日放在其实际日期位置。读取的是小型历史统计量，不再扫描历史原始样本。

```mermaid
flowchart TD
  X["每日 alpha 窄表"] --> D["成熟日 Gram 计算"]
  Y["label 与样本权重"] --> D
  D --> S["日级 Parquet 与固定月块"]
  S --> F["fit：窗口汇总与求解"]
  F --> M["系数 Parquet"]
  M --> P["实际生效记录"]
  P --> I["infer：当日预测"]
  X --> I
  I --> O["预测 Parquet"]
```

# 四、最简 Parquet Schema 与数学对应

输入 alpha、label、sample_weight 继续沿用各自的日级窄表。以下新增缓存只保存统计量与模型；不同数据集版本使用独立路径，有序 alpha 清单、label／w 定义、mask、float64 精度和归约规则放在版本元数据中。

## 4.1 日级统计量表 `ridge_daily_stats.pqt`

唯一键：同一数据集版本下的 (trade_date, source_fp)。source_fp 对应当日实际使用的 X/y/w、股票轴及有效样本集合；一次窗口汇总对每个日期只选择一份冻结版本。

- **trade_date**（DATE）：日贡献对应的样本日期 t。
- **source_fp**（STRING）：当日冻结输入的内容指纹，关联可追溯的来源版本清单。
- **n_used**（INT64）：实际参与训练的股票数。
- **j_flat**（定长 DOUBLE 数组，长度 (K+2)²）：按 C 顺序展开的 J_t。

一行表示一个日贡献，读取后直接 reshape 成完整矩阵。完整矩阵整体参与汇总，无需展开成大量 (i,j,value) 元素行。Parquet 保留 Arrow schema，加载时校验数组长度、布局和特征顺序。

## 4.2 窗口快照表 `ridge_checkpoint.pqt`

唯一键：checkpoint_id。

- **checkpoint_id**（STRING）：不可变窗口快照身份。
- **start_date、end_date**（DATE）：本次训练样本窗口的左右边界。
- **n_used**（INT64）：当前窗口有效样本数之和。
- **j_flat**（定长 DOUBLE 数组）：当前窗口的 J_D。

每个 checkpoint 关联窗口输入摘要、实际源版本、归约版本及提交状态。完整自然月可以另存相同矩阵布局的 block_stats，作为可重建加速层；月块由明确的日贡献生成，不代表另一套样本真源。

## 4.3 模型系数表 `ridge_coef.pqt`

唯一键：model_id。

- **model_id**（STRING）：不可变模型身份。
- **coef**（定长 DOUBLE 数组，长度 K）：按固定 alpha 顺序保存的 β。
- **intercept**（DOUBLE）：本文恒为 0。

每个模型关联有序 alpha 清单、λ、loss_norm=sum、训练窗口、输入指纹、数值版本和求解报告。模型文件按 model_id 独立保存，infer 根据 pin 直接定位，避免扫描全部模型。预测继续按 (trade_date, tid, value) 保存，实际使用的模型和输入版本放在分区来源记录中。

## 4.4 从表中还原数学对象

取 K 个 alpha，使用 Python 的零起始索引：

```py
J = j_flat.reshape(K + 2, K + 2)
G = J[:K, :K]         # X.T @ W @ X
h = J[:K, K + 1]      # X.T @ W @ y
weight_sum = J[K, K]  # sum(w)
label_square = J[K + 1, K + 1]  # y.T @ W @ y
beta = coef          # 与有序 alpha 清单一一对应
```

同一份 J 可以供不同 λ 的模型求解，因为正则项未进入缓存。若 alpha 顺序、标准化、权重或样本筛选规则改变，则需要新的统计量版本。

日贡献逻辑按日，已关闭月份物理打包；当月新贡献写为不可变文件。compaction 后通过 manifest 切换物理映射，不能把打包前后的同一日贡献重复计入，也不能向已经提交的 Parquet 原地追加。

# 五、NumPy 数值实现与算例校验

以下代码对应第二节，包含日贡献构建、无截距 Ridge 求解、预测和原始样本对照。数组须提前按相同证券与因子顺序对齐。Parquet 读写、PIT 选择、窗口日程与提交由第三、四节的应用层负责；底层函数只执行内存计算。

```py
import numpy as np

def daily_stats(X, y, w):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] == 0:
        raise ValueError("X must have shape (N, K), K > 0")
    if y.shape != (X.shape[0],) or w.shape != y.shape:
        raise ValueError("input shape mismatch")
    if np.any(w < 0):
        raise ValueError("negative sample weight")
    keep = (np.isfinite(X).all(axis=1) & np.isfinite(y)
            & np.isfinite(w) & (w > 0))
    # 列顺序：[Alpha 0 ... Alpha K-1, 常数 1, label]
    Z = np.column_stack([X[keep], np.ones(keep.sum()), y[keep]])
    Z *= np.sqrt(w[keep])[:, None]
    return Z.T @ Z, int(keep.sum())

def solve_ridge(J, k, lam):
    J = np.asarray(J, dtype=np.float64)
    if J.shape != (k + 2, k + 2) or not np.isfinite(J).all():
        raise ValueError("invalid statistics")
    if not np.isfinite(lam) or lam <= 0 or J[k, k] <= 0:
        raise ValueError("positive lambda and positive total weight required")
    G = J[:k, :k].copy()
    G.flat[::k + 1] += lam        # sum-loss；惩罚只加入这一次
    h = J[:k, k + 1]
    return np.linalg.solve(G, h)  # 不显式求逆；不添加未声明的 jitter

def infer_array(X, beta):
    X = np.asarray(X, dtype=np.float64)
    beta = np.asarray(beta, dtype=np.float64)
    if (X.ndim != 2 or beta.shape != (X.shape[1],)
            or not np.isfinite(beta).all()):
        raise ValueError("feature/coefficient shape mismatch")
    out = np.full(X.shape[0], np.nan)
    keep = np.isfinite(X).all(axis=1)
    out[keep] = X[keep] @ beta
    return out

X1 = np.array([[1, 0], [0, 1]], dtype=float)
y1 = np.array([1, 2], dtype=float)
w1 = np.array([1, 2], dtype=float)
X2 = np.array([[1, 1], [2, 1]], dtype=float)
y2 = np.array([3, 4], dtype=float)
w2 = np.ones(2)

J1, n1 = daily_stats(X1, y1, w1)
J2, n2 = daily_stats(X2, y2, w2)
J = J1 + J2
beta = solve_ridge(J, k=2, lam=1.0)
prediction = infer_array([[2, -1]], beta)

# 对照原始样本上的加权 Ridge：将惩罚写成附加的两行。
X = np.vstack([X1, X2])
y = np.concatenate([y1, y2])
w = np.concatenate([w1, w2])
A = np.vstack([np.sqrt(w)[:, None] * X, np.eye(2)])
b = np.concatenate([np.sqrt(w) * y, np.zeros(2)])
direct = np.linalg.lstsq(A, b, rcond=None)[0]
np.testing.assert_allclose(beta, direct, atol=1e-12, rtol=1e-12)
np.testing.assert_allclose(beta, [27/26, 41/26], atol=1e-12)
np.testing.assert_allclose(prediction, [0.5], atol=1e-12)
np.testing.assert_allclose(
    solve_ridge(J - J1, k=2, lam=1.0), [4/3, 1], atol=1e-12
)
assert n1 + n2 == 4 and J[2, 2] == 5  # 样本数与总权重不同
np.set_printoptions(precision=6)
print("coef:", beta)
print("prediction:", prediction)
print("n_used:", n1 + n2, "weight_sum:", J[2, 2])
```

运行输出为：

```txt
coef: [1.038462 1.576923]
prediction: [0.5]
n_used: 4 weight_sum: 5.0
```

算例已对照原始加权样本的 Ridge 求解运行通过，同时验证了移出第一天后的系数。额外核验覆盖缺失行筛选、逐日统计量相加、rolling 移除和无有效样本日；无有效样本日可保存零贡献，但整个训练窗口总权重为零时拒绝拟合。

生产求解还需记录方程残差并检查数值稳定性。分解失败或数值质量不合格时按明确策略拒绝，不能通过未声明的 jitter 改变模型。

## 5.1 进阶演示：200 维、512 日窗口的季度 FIFO

以下示例独立于上面的二因子算例，可以单独运行。实现拆成三个层次：`ParquetStore` 负责文件读写，`WindowStatistics` 表示一份窗口统计量，`RollingRidgeTrainer` 负责构建日贡献、维护 FIFO 和求解系数。配置、输入样本、日贡献、窗口快照、模型及本轮增减摘要全部使用 Parquet；不以 JSON、CSV、NPY 或 Pickle 保存状态。

设上一季度训练窗口为交易日编号 \[0,511\]，本季度成熟样本截止日推进 63 天：

- 上次窗口：保留 512 天的累计 Gram，同时保存这 512 个日期的有序队列。
- 本次进入：样本日 \[512,574\]，读取这 63 天的 X/y/w，分别生成日贡献，再汇总为新进入季度的 Gram。
- 本次离开：样本日 \[0,62\]，读取之前已保存的日贡献，汇总为过期 Gram；不重读这些日期的 X/y/w。
- 本次保留：样本日 \[63,574\]，仍然正好 512 天。

$$
J_{\mathrm{new}}=J_{[0,511]}+\underbrace{\sum_{t=512}^{574}J_t}_{\text{本轮进入}}-\underbrace{\sum_{t=0}^{62}J_t}_{\text{FIFO 移出}}.
$$

**仅保存上次 512 天的总 Gram 不够。** 总矩阵不能拆回最早 63 天的贡献；要支持后续 FIFO，还必须保留可按日期读取的日级 Gram，或其他能够精确覆盖离开集合的分块统计量。这里选择日级 Gram，并额外保存队列日期。常数行列用于保留统计量，模型仍然不拟合截距。

63 只是示例中的季度步长，不是日历规则。真实调用应在每个季度末，按第三节先确定信息截止日 c，再得到成熟样本截止日 e，把 e 传入 `fit(training_end_day=...)`。进入和离开日期由两个窗口的集合差决定；季度有 60、64 个交易日或者跳过一个季度，都不能写死移动 63 天。示例日历只排除周末，不处理交易所节假日，也不用于验证 PIT 或 6 日成熟间隔。

## 5.2 I/O 流程：每一轮读什么、写什么

每个存储目录绑定一份冻结输入版本和一套训练配置。示例中的日期字段使用 ISO 日期字符串；特征与矩阵均使用 float64。`features`、`gram` 和 `coefficients` 使用 Arrow 固定长度数组，并写入 Parquet schema。

| 路径 | 保存内容 | 是否为下一轮 FIFO 必需 |
| --- | --- | --- |
| `configuration/series.parquet` | 有序特征名、512 日窗口、λ、sum-loss、矩阵布局、交易日历 | 是，用于校验系列配置与输入兼容性 |
| `samples/{day}.parquet` | 证券索引、200 维特征、label、sample_weight | 新日贡献构建时需要；旧日原始输入保留以便审计和重建 |
| `daily_statistics/{day}.parquet` | 当日日期、有效样本数、202×202 增广 Gram | 是，新增日可复用，过期日可按日期扣除 |
| `checkpoints/{end_day}.parquet` | 当前 512 个日期的有序队列、有效样本数之和、累计 Gram | 是，下次直接加载这份完整窗口状态 |
| `models/{end_day}.parquet` | 200 维 coefficients、零截距、checkpoint 身份、方程相对残差 | fit 递推不需要；infer 需要冻结系数 |
| `updates/{end_day}.parquet` | 上次 checkpoint 身份、进入／离开日期、进入／离开 Gram、模型身份、原始日读取数 | 非必需，便于观察本轮递推与审计 |

\*\*首次 fit：\*\*读取 512 天样本 → 保存 512 份日贡献 → 汇总首个窗口 → 保存 checkpoint 和模型 → 保存本轮摘要。

\*\*后续 fit：\*\*读取配置与上次 checkpoint → 计算进入／离开日期 → 只为缺失的新日贡献读取原始样本 → 读取进入日和离开日的小型 Gram → 执行“旧窗口 + 进入 − 离开” → 保存新的 checkpoint、模型与摘要。旧 checkpoint 不覆盖；离开当前窗口的日贡献也不立即删除。

合成数据生成器会先写出全部演示输入，这是测试准备，不是 fit 读取未来数据。fit 只按传入的成熟截止日选择窗口。`raw_days_read` 记录该次 fit 为补齐日贡献读取了多少天的 X/y/w；缓存已经准备好时可为 0。独立校验函数会故意重读全窗，它不属于日常 fit 的热路径。

真实输入若仍是原有的每日窄表，只需替换 `read_samples` 适配器，在其中完成证券索引和因子顺序对齐；训练器与 FIFO 逻辑不变。示例为了单文件可运行，把同日输入保存到一张 Parquet 表。

## 5.3 完整封装代码

依赖：`numpy`、`pyarrow`。默认每日 32 只合成股票，特征维数仍为 200，窗口仍为 512 日；设置环境变量 `DEMO_N=3000` 可放大截面。较小截面只为了缩短演示运行时间，不改变滚动逻辑。`fit` 返回的是 checkpoint 和候选模型身份，不执行模型上线 pin，也不生成预测。

```py
from dataclasses import dataclass
from pathlib import Path
from tempfile import mkdtemp
import os
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class WindowStatistics:
    sample_days: list[str]
    gram_matrix: np.ndarray
    sample_count: int


class ParquetStore:
    """一个目录对应一份冻结输入版本；本示例不覆盖已存在的产物。"""

    def __init__(self, directory, feature_count):
        self.directory = Path(directory)
        self.feature_count = feature_count
        self.matrix_size = feature_count + 2

    def file_path(self, category, record_id):
        return self.directory / category / f'{record_id}.parquet'

    def write_record(self, category, record_id, record):
        file_path = self.file_path(category, record_id)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if file_path.exists():
            raise FileExistsError(file_path)
        table = pa.Table.from_pylist([record])
        # 矩阵和系数显式采用固定长度 float64 列表。
        for field_name in record:
            if field_name.endswith('_gram') or field_name == 'gram':
                field_type = pa.list_(pa.float64(), self.matrix_size ** 2)
            elif field_name == 'coefficients':
                field_type = pa.list_(pa.float64(), self.feature_count)
            elif field_name.endswith('_days') or field_name == 'feature_names':
                field_type = pa.list_(pa.string())
            elif field_name.endswith('_id'):
                field_type = pa.string()
            else:
                continue
            column_index = table.schema.get_field_index(field_name)
            table = table.set_column(column_index, field_name,
                                     pa.array([record[field_name]], type=field_type))
        temporary_path = file_path.with_suffix('.tmp')
        pq.write_table(table, temporary_path, compression='zstd')
        temporary_path.replace(file_path)
        return file_path

    def read_record(self, category, record_id):
        return pq.read_table(self.file_path(category, record_id)).to_pylist()[0]

    def write_samples(self, sample_day, features, labels, sample_weights):
        file_path = self.file_path('samples', sample_day)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        if file_path.exists():
            raise FileExistsError(file_path)
        table = pa.table({
            'security_id': np.arange(len(labels)),
            'features': pa.array(features.tolist(),
                                 type=pa.list_(pa.float64(), self.feature_count)),
            'label': labels,
            'sample_weight': sample_weights,
        })
        temporary_path = file_path.with_suffix('.tmp')
        pq.write_table(table, temporary_path, compression='zstd')
        temporary_path.replace(file_path)

    def read_samples(self, sample_day):
        table = pq.read_table(self.file_path('samples', sample_day))
        return (np.asarray(table['features'].to_pylist(), dtype=np.float64),
                table['label'].to_numpy(), table['sample_weight'].to_numpy())

    def save_statistics(self, category, record_id, statistics):
        return self.write_record(category, record_id, {
            'sample_days': statistics.sample_days,
            'sample_count': statistics.sample_count,
            'gram': statistics.gram_matrix.ravel().tolist(),
        })

    def load_statistics(self, category, record_id):
        record = self.read_record(category, record_id)
        gram_matrix = np.asarray(record['gram'], dtype=np.float64)
        gram_matrix = gram_matrix.reshape(self.matrix_size, self.matrix_size)
        if not np.isfinite(gram_matrix).all():
            raise ValueError('Non-finite persisted Gram matrix')
        return WindowStatistics(record['sample_days'], gram_matrix,
                                record['sample_count'])


class RollingRidgeTrainer:
    def __init__(self, store, trading_days, feature_names,
                 window_length=512, ridge_penalty=10.0):
        if (window_length <= 0 or not np.isfinite(ridge_penalty)
                or ridge_penalty <= 0):
            raise ValueError('Positive window length and penalty required')
        if len(feature_names) != store.feature_count:
            raise ValueError('Feature count mismatch')
        if trading_days != sorted(set(trading_days)):
            raise ValueError('Trading days must be unique and increasing')
        self.store = store
        self.trading_days = trading_days
        self.feature_names = feature_names
        self.window_length = window_length
        self.ridge_penalty = ridge_penalty
        configuration = {
            'feature_names': feature_names, 'window_length': window_length,
            'ridge_penalty': ridge_penalty, 'loss_normalization': 'sum',
            'intercept': 0.0, 'matrix_layout': 'features,constant,label;C;float64',
            'trading_days': trading_days,
        }
        configuration_path = store.file_path('configuration', 'series')
        if configuration_path.exists():
            if store.read_record('configuration', 'series') != configuration:
                raise ValueError('Configuration differs from persisted series')
        else:
            store.write_record('configuration', 'series', configuration)

    def prepare_daily_statistics(self, sample_day):
        if self.store.file_path('daily_statistics', sample_day).exists():
            return 0  # 缓存命中：不读取这一天的原始样本
        features, labels, sample_weights = self.store.read_samples(sample_day)
        if (features.ndim != 2 or features.shape[1] != self.store.feature_count
                or labels.shape != (features.shape[0],)
                or sample_weights.shape != labels.shape):
            raise ValueError('Invalid input shapes')
        if np.any(sample_weights < 0):
            raise ValueError('Negative sample weights')
        valid_rows = (np.isfinite(features).all(axis=1) & np.isfinite(labels)
                      & np.isfinite(sample_weights) & (sample_weights > 0))
        augmented_features = np.column_stack((
            features[valid_rows], np.ones(valid_rows.sum()), labels[valid_rows]))
        augmented_features *= np.sqrt(sample_weights[valid_rows])[:, None]
        statistics = WindowStatistics(
            [sample_day], augmented_features.T @ augmented_features,
            int(valid_rows.sum()))
        self.store.save_statistics('daily_statistics', sample_day, statistics)
        return 1

    def sum_daily_statistics(self, sample_days):
        gram_matrix = np.zeros((self.store.matrix_size, self.store.matrix_size))
        sample_count = 0
        for sample_day in sample_days:
            statistics = self.store.load_statistics('daily_statistics', sample_day)
            gram_matrix += statistics.gram_matrix
            sample_count += statistics.sample_count
        return WindowStatistics(list(sample_days), gram_matrix, sample_count)

    def fit(self, training_end_day, previous_checkpoint_id=None):
        # training_end_day 已是上游解析好的成熟样本日，不是季末信息截止日。
        end_index = self.trading_days.index(training_end_day)
        start_index = end_index - self.window_length + 1
        if start_index < 0:
            raise ValueError('Not enough mature trading days')
        window_days = self.trading_days[start_index:end_index + 1]
        if previous_checkpoint_id is None:
            previous = self.sum_daily_statistics([])
        else:
            previous = self.store.load_statistics('checkpoints', previous_checkpoint_id)
            if training_end_day <= previous.sample_days[-1]:
                raise ValueError('Training endpoints must advance')
        previous_day_set, window_day_set = set(previous.sample_days), set(window_days)
        entering_days = [day for day in window_days if day not in previous_day_set]
        leaving_days = [day for day in previous.sample_days if day not in window_day_set]
        # 连续向前推进时，FIFO 移出的日期必须恰好是旧队列前缀。
        assert previous.sample_days[:len(leaving_days)] == leaving_days
        next_queue = previous.sample_days[len(leaving_days):] + entering_days
        assert next_queue == window_days

        raw_days_read = sum(self.prepare_daily_statistics(day) for day in entering_days)
        entering = self.sum_daily_statistics(entering_days)
        leaving = self.sum_daily_statistics(leaving_days)
        window_gram = previous.gram_matrix + entering.gram_matrix - leaving.gram_matrix
        window_gram = (window_gram + window_gram.T) * 0.5
        sample_count = previous.sample_count + entering.sample_count - leaving.sample_count
        feature_count = self.store.feature_count
        if not np.isfinite(window_gram).all() or window_gram[feature_count, feature_count] <= 0:
            raise ValueError('Invalid window statistics or zero total weight')
        regularized_gram = (window_gram[:feature_count, :feature_count]
                            + self.ridge_penalty * np.eye(feature_count))
        feature_label_product = window_gram[:feature_count, feature_count + 1]
        cholesky_factor = np.linalg.cholesky(regularized_gram)
        coefficients = np.linalg.solve(cholesky_factor.T,
            np.linalg.solve(cholesky_factor, feature_label_product))
        relative_residual = np.linalg.norm(
            regularized_gram @ coefficients - feature_label_product
        ) / max(np.linalg.norm(feature_label_product), 1.0)
        if not np.isfinite(coefficients).all() or relative_residual > 1e-10:
            raise ArithmeticError('Ridge solve failed numerical checks')

        checkpoint_id = model_id = training_end_day
        self.store.save_statistics('checkpoints', checkpoint_id,
            WindowStatistics(next_queue, window_gram, sample_count))
        self.store.write_record('models', model_id, {
            'coefficients': coefficients.tolist(), 'intercept': 0.0,
            'checkpoint_id': checkpoint_id, 'relative_residual': float(relative_residual),
        })
        # 保存本轮增减摘要，便于观察和审计；不是下一轮递推的必要输入。
        self.store.write_record('updates', checkpoint_id, {
            'previous_checkpoint_id': previous_checkpoint_id,
            'entering_days': entering_days, 'leaving_days': leaving_days,
            'entering_gram': entering.gram_matrix.ravel().tolist(),
            'leaving_gram': leaving.gram_matrix.ravel().tolist(),
            'checkpoint_id': checkpoint_id, 'model_id': model_id,
            'raw_days_read': raw_days_read,
        })
        print(f'{training_end_day}: enter={len(entering_days)}, '
              f'leave={len(leaving_days)}, raw_days_read={raw_days_read}, '
              f'window={len(next_queue)}, samples={sample_count}')
        return checkpoint_id, model_id


def create_synthetic_samples(store, trading_days, securities_per_day):
    generator = np.random.default_rng(20261028)
    true_coefficients = generator.normal(size=store.feature_count) / np.sqrt(store.feature_count)
    for sample_day in trading_days:
        features = generator.normal(size=(securities_per_day, store.feature_count))
        labels = features @ true_coefficients + generator.normal(scale=0.3, size=securities_per_day)
        sample_weights = generator.uniform(0.2, 2.0, size=securities_per_day)
        store.write_samples(sample_day, features, labels, sample_weights)


def verify_against_full_refit(trainer, checkpoint_id, model_id):
    # 仅验收时执行：这里故意重读全窗，日常 fit 不走这条路径。
    persisted = trainer.store.load_statistics('checkpoints', checkpoint_id)
    recomputed = trainer.sum_daily_statistics(persisted.sample_days)
    np.testing.assert_allclose(persisted.gram_matrix, recomputed.gram_matrix,
                               atol=1e-8, rtol=1e-10)
    assert persisted.sample_count == recomputed.sample_count
    daily_samples = [trainer.store.read_samples(day) for day in persisted.sample_days]
    features = np.concatenate([sample[0] for sample in daily_samples])
    labels = np.concatenate([sample[1] for sample in daily_samples])
    weights = np.concatenate([sample[2] for sample in daily_samples])
    valid_rows = (np.isfinite(features).all(1) & np.isfinite(labels)
                  & np.isfinite(weights) & (weights > 0))
    weighted_features = features[valid_rows] * np.sqrt(weights[valid_rows])[:, None]
    weighted_labels = labels[valid_rows] * np.sqrt(weights[valid_rows])
    augmented_design = np.vstack((weighted_features,
        np.sqrt(trainer.ridge_penalty) * np.eye(trainer.store.feature_count)))
    augmented_labels = np.concatenate((weighted_labels, np.zeros(trainer.store.feature_count)))
    direct_coefficients = np.linalg.lstsq(augmented_design, augmented_labels, rcond=None)[0]
    model = trainer.store.read_record('models', model_id)
    np.testing.assert_allclose(model['coefficients'], direct_coefficients, atol=1e-9, rtol=1e-9)
    print('FIFO / full Gram / raw weighted Ridge: PASS')


if __name__ == '__main__':
    output_directory = Path(mkdtemp(prefix='rolling_ridge_'))
    # 合成日历只排除周末；真实应用应传入交易所交易日历。
    trading_days = np.busday_offset('2020-01-01', np.arange(638)).astype(str).tolist()
    store = ParquetStore(output_directory, feature_count=200)
    create_synthetic_samples(store, trading_days,
                             securities_per_day=int(os.environ.get('DEMO_N', '32')))
    previous_checkpoint_id = None
    for endpoint_index in [511, 574, 637]:
        # 每次新建训练器，强制从 Parquet 恢复配置和上一窗口状态。
        trainer = RollingRidgeTrainer(store, trading_days,
            [f'alpha_{index:03d}' for index in range(200)],
            window_length=512, ridge_penalty=10.0)
        previous_checkpoint_id, model_id = trainer.fit(
            trading_days[endpoint_index], previous_checkpoint_id)
    verify_against_full_refit(trainer, previous_checkpoint_id, model_id)
    print('Artifacts:', output_directory)
```

## 5.4 运行结果、恢复能力与实现边界

在默认截面大小 32、200 维特征下，三次拟合输出如下：

```txt
2021-12-16: enter=512, leave=0, raw_days_read=512, window=512, samples=16384
2022-03-15: enter=63, leave=63, raw_days_read=63, window=512, samples=16384
2022-06-10: enter=63, leave=63, raw_days_read=63, window=512, samples=16384
FIFO / full Gram / raw weighted Ridge: PASS
```

这里的日期是合成日历中的成熟样本截止日，不代表真实季度末。每轮都重新构造训练器，并从 Parquet 加载配置与上次窗口；旧窗口矩阵不依赖进程内变量。独立校验同时检查：递推 Gram 与完整 512 日贡献重新求和一致、有效样本总数一致，以及从原始加权样本构造增广最小二乘所得系数与缓存求解一致。默认规模已运行通过；每日 3000 只股票的规模没有在此作性能基准。

需要区分演示与生产的边界：

- **本示例突出 FIFO 热路径。** `fit` 不为每轮重新扫描全部 512 份日贡献；全窗重算只出现在验收函数。长期运行仍按第三节的固定月块／边界日顺序周期性重建或在正式提交前 canonical 归约，以控制累积浮点误差。
- **上次 checkpoint 必须与当前系列兼容。** 示例通过同一冻结版本目录和 Parquet 配置校验限定使用范围。生产中还须按第六节补齐输入内容指纹、PIT 快照、数值版本及引用校验，不能在同一路径下改写历史样本后继续复用旧贡献。
- **单文件保存不等于事务提交。** 代码使用 Parquet 临时文件加 rename，且拒绝覆盖已有产物；没有实现多文件原子提交、并发写入、fsync、幂等恢复或发布 pin。临时文件的内容也仍是 Parquet。发生半途失败后不能把目录中的任意文件都视为已提交；生产需由提交目录或 manifest 明确可见产物，若要求落盘文件全部是 Parquet，manifest 本身也应使用 Parquet，并另行设计原子提交协议。
- **示例用截止日作为目录内身份。** 真实多版本或多次请求不能只靠日期命名，应引入不可变 checkpoint_id／model_id，保留旧模型和已服务记录。日贡献的数学身份与 λ 无关；当前配置目录隔离便于演示，生产可进一步共享相同输入规格的日贡献。
- **示例保留所有日贡献以便回放。** 只做单系列连续前推时，可以在明确恢复与审计策略后回收不再被任何窗口引用的贡献；不能仅因日期已经出队就删除仍被旧 checkpoint 或回放引用的数据。

# 六、缓存一致性与性能边界

## 6.1 PIT、提交与故障恢复

缓存可以复用的前提是输入有明确的历史版本。每份日贡献关联当日 X/y/w/axis/mask 的实际修订版；每个模型关联实际训练窗口与数值规则；每条预测关联实际生效 pin 和当日特征快照。

样本日期、输入知识时间、缓存生成时间和模型生效时间分别记录。今天重建历史缓存时，仍须选择当时允许使用的源版本；文件今天生成不意味着其中的最新源在过去可知。冻结历史发生修订时生成新版本，旧 checkpoint、系数、预测和已服务 pin 保留。

Parquet 保存数值，manifest 管理可见性。单机可使用 SQLite：先写临时文件、校验并 fsync，在同一文件系统内原子 rename 并同步目录，再通过单写者事务登记。读者仅消费已提交清单；崩溃产生的未登记文件不可见，重试从最后已提交状态恢复，不对旧文件原地 +=。

重复 request_id 与相同内容返回相同结果；同一 request_id 对应不同内容则拒绝。模型登记、生效和预测提交具有各自明确边界，拟合成功不能替代生效记录。

逻辑内容 hash 对规范化数值及 schema 计算；服务文件 hash 对实际 Parquet 字节计算。压缩与打包可以改变文件字节，但不能改变统计量身份；已发布模型仍保存精确服务文件及其 hash。

## 6.2 时间复杂度：节省的是历史重复计算

设 T 为历史交易日数，N 为平均有效截面大小，K 为 alpha 数，Q 为重训次数，Δ 为一次新增的成熟日期数，B 为当前窗口涉及的固定月块数。以下分析不计文件解码、对齐和元数据查询，分别列出数值计算与数据读取。

### 6.2.1 单日、单次拟合与推理

| 阶段 | 数值计算量 | 主要读取 |
| --- | --- | --- |
| 构建单日 J_t | O(NK²) | 当日 X、y、w，规模 O(NK) |
| 补齐 Δ 日贡献 | O(ΔNK²) | 仅缺失日期的原始输入 |
| 快速状态增加／移出 d 日 | O(dK²) | 进入、离开日期的小型日贡献 |
| canonical 窗口归约 | O((B+b)K²) | 固定月块及 b 个边界残日 |
| 从完整窗口求解 β | O(K³) | 一份 O(K²) 的窗口统计量 |
| 当日 infer | O(NK) | 当日 X 与 O(K) 系数 |

b 是未由完整月块覆盖的边界交易日数；固定窗通常涉及左右两个边界月，expanding 的起点若非月初也存在左边界。第一次创建月块需要汇总其日贡献，后续相同输入版本直接复用。

**缓存不降低第一次计算 Gram 的复杂度，而是让每个冻结日期只承担一次 O(NK²) 的工作。** 每个锚点仍对完整目标求解一次 β；O(K³) 的求解成本在两条路径中均存在。

### 6.2.2 多季度 expanding 的累计成本

若第 q 次拟合使用 T_q 个日期，朴素路径每季重新读取原始样本并计算 Gram：

$$
C_{\mathrm{naive}}=O\!\left(NK^2\sum_{q=1}^{Q}T_q+QK^3\right).
$$

设所有拟合窗口覆盖的不同日期总数为 U，采用日贡献与月块后：

$$
C_{\mathrm{cached}}=
O\!\left(UNK^2+
K^2\sum_{q=1}^{Q}(B_q+b_q)+QK^3\right).
$$

对于 expanding，U 等于最后一个训练截止日之前的样本日期数。第一次遍历历史后，重复计算原始交叉乘积的部分被小型统计量归约替代；原始输入读取也从重复扫描各历史前缀变为每个冻结日期读取一次。

以简化交易日历说明累计收益：每年 252 日、每季 63 日，总计 2520 日；观察 512 日后，首次拟合截止 c=567，此后至 c=2520 共 32 次。按 gap=6，各次训练截止为 561、624、……、2514：

$$
\sum_{q=1}^{32}T_q
=\frac{32(561+2514)}{2}=49200,\qquad
U=2514.
$$

朴素路径累计计算相当于 49,200 个“单日 Gram”，缓存路径只计算 2,514 个，原始 Gram 构建工作量约减少至 1/19.57。该比例适用于这组 expanding 日程下的原始扫描与交叉乘积工作，不代表端到端耗时一定加速 19.57 倍。canonical 归约、solve、Parquet 与提交开销仍需计入。

固定长度 rolling(L) 的相应比较是 QL 对 U，且 U 为各实际窗口的并集大小；日程稀疏或窗口不相交时，不能直接套用 expanding 的倍数。

### 6.2.3 缓存命中后的 I/O

K=100 时，63 个日贡献的完整矩阵载荷约 5.24 MB；同样 63 日的 float32 特征约 75.6 MB，后者还未计 y、w、证券索引和文件元数据。若日贡献已提前生成，fit 不再读取这批原始特征；若尚未生成，该次读取仍然必须完成。

正式提交前的 canonical 归约可能重读历史月块。10 年至多约 120 个月块，K=100 时这些块的矩阵载荷合计约 10.0 MB，另加边界残日。因此本方案避免的是重复读取历史原始样本，并非承诺每次 fit 只读取新增日或一个旧 checkpoint。

## 6.3 空间占用：磁盘载荷、运行内存与并发

### 6.3.1 日贡献相对于原始样本的压缩效率

原始单日特征有 NK 个数值，完整增广 Gram 有 (K+2)² 个 float64 数值。若原始 X 为 float32，两者的载荷比为：

$$
\frac{\operatorname{bytes}(X_t)}
{\operatorname{bytes}(J_t)}
=
\frac{4NK}{8(K+2)^2}
=\frac{NK}{2(K+2)^2}.
$$

取 T=2520、N=3000，以下使用十进制 MB／GB，尚未考虑 Parquet 压缩：

| 数值载荷 | K=50 | K=100 |
| --- | --- | --- |
| 单日 X，float32 | 0.60 MB | 1.20 MB |
| 10 年 X，float32 | 1.512 GB | 3.024 GB |
| 单日完整 J，float64 | 21,632 字节 | 83,232 字节 |
| 10 年日贡献 | 54.51 MB | 209.74 MB |
| X 载荷 ÷ 日贡献载荷 | 约 27.7 倍 | 约 14.4 倍 |
| 120 个月块 | 2.60 MB | 9.99 MB |
| 32 个窗口 checkpoint | 0.69 MB | 2.66 MB |
| 32 个模型的系数 | 12.8 KB | 25.6 KB |

10 年日贡献、120 个月块与 32 个 checkpoint 的纯矩阵载荷合计约为 57.8 MB／222.4 MB。月块和 checkpoint 的额外载荷约为日贡献的 6%；它们换取更少的读取与更直接的恢复。

以上比较只包含 X 与统计量。若 y 使用 float32、w 使用 float64，两者在 756 万样本上还分别占约 30.24 MB、60.48 MB；它们已由增广 J 压缩表达。证券索引、mask、版本与文件元数据另计。

**这是拟合所需历史信息的压缩，不是删除原始数据的依据。** 原始资产仍用于审计、输入修订、变更预处理及重建缓存。采用缓存后的系统总磁盘占用增加了统计量层；节省的是训练时的读取量与重复物化空间。

该压缩只对固定平方损失和既定输入规格充分。若需要逐样本残差、逐股票误差归因或重新选择样本，原始 X/y/w 仍然必要。随 K 增长，Gram 按 K² 增长；N 较大、K 较小时最有利，不能将当前压缩倍数推广到任意高维模型。

### 6.3.2 单个 worker 的运行内存

| 阶段 | 渐近内存 | K=100、N=3000 时的主要数组 |
| --- | --- | --- |
| 单日构建 | O(NK+K²) | float64 X 约 2.40 MB；加权增广 Z 约 2.45 MB；J 约 0.083 MB |
| 窗口归约 | O(K²)，另加读取批次 | 累积 J 约 0.083 MB；无需加载全历史样本 |
| Ridge solve | O(K²) | 系数矩阵及分解工作区为若干个 K×K 数组 |
| 当日 infer | O(NK+N+K) | float64 X 约 2.40 MB；输出约 0.024 MB；β 为 800 字节 |

第五节 NumPy 示例会同时保留原 X、mask 筛选副本和 Z；还可能持有 float32 输入、Arrow 解码缓冲及 BLAS 工作区。因此表中是主要数组的载荷，不能直接当作 RSS 峰值。日构建的工作内存通常为若干份单日矩阵，历史跨度 T 不进入其渐近内存。

相比之下，一次性物化 10 年 float64 X，K=100 时仅特征数组就约 6.048 GB。朴素方法也可以按日流式归约，将内存降至同样的 O(NK+K²)；缓存的独立优势是避免每季重新流式读取并计算历史，不能把“流式处理”的全部内存收益归于 Gram 持久化。

并发 P 个日级 worker 时，工作内存近似随 P 增长；输入页缓存可能共享，但各 worker 的 NumPy 临时数组和分解工作区通常独立。应按实际峰值选择 worker 数和读取批次，而非把全部 CPU 核同时用于构建。

## 6.4 Parquet 的实际空间效率与优化顺序

完整矩阵 J 对称，只保存上三角可将元素数从 d² 降为 d(d+1)/2，其中 d=K+2。K=100 时，10 年日贡献可由约 209.74 MB 降至 105.90 MB；K=50 时由 54.51 MB 降至 27.78 MB。

首版仍保留完整矩阵，以便直接 reshape 和整体计算；当前额外占用较小。若多套输入规格使缓存显著膨胀，再引入上三角布局，并升级 state_schema，不能让新旧布局混读。

其他空间与读取优化按以下顺序处理：

- **先控制小文件**：日贡献逻辑按日、关闭月份物理打包。元数据与文件打开成本不随矩阵载荷同比缩小，单日或单系数文件的真实大小可能明显高于数组大小。
- **再复用相同统计量**：同一 X/y/w/mask 规格下，不同 λ 共享日贡献、月块和相同窗口汇总，只新增各自系数与训练记录。日贡献的数学身份不应包含 λ。
- **最后调整编码与压缩**：在实际日贡献上比较编码／压缩前后的文件字节、读取延迟和 CPU 成本。相关数值不等于能按固定比例压缩，不提前承诺压缩率。
- **区分物理整理与历史修订**：compaction 用新文件表达同一逻辑内容；PIT 修订保留不同历史内容。前者不能造成重复计数，后者的保留空间不能作为可随意淘汰的普通缓存估算。

性能报告同时记录文件总字节、文件数、实际读取字节、解码时间和峰值 RSS。系数载荷虽只有数百字节，Parquet 打开和解码仍有固定成本；推理服务应按精确模型身份缓存系数，避免每条股票或每次矩阵调用都重新读文件。

## 6.5 落地顺序与验收

实施按“数值内核 → Parquet 状态层 → fit → infer → 生产回放”依次完成。主要验收包括：

- **数学一致性**：同窗缓存求解与原始样本 Ridge 在声明的绝对、相对容差内一致；列顺序、mask、λ 与损失归一化一致。
- **窗口正确性**：启动期、6 日成熟边界、跨季暂缓样本补入、rolling 移出及跳过锚点均不漏不重。
- **存储一致性**：float64 保存重载、compaction 和崩溃重试不改变逻辑输入；不同布局和数据集版本拒绝混加。
- **推理隔离**：infer 只读取指定模型和当日 alpha；缺失行保持 NaN，重试不切换模型，使用日平移仅执行一次。
- **历史回放**：未来数据或未来修订不能改变历史模型；as_served 使用当时实际服务的模型和预测。
- **性能测量**：分别记录冷、热缓存下的读取、对齐、Gram、solve、infer、写入与内存峰值，不以纯内存微基准代替端到端耗时。
