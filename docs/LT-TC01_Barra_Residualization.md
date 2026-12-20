# LT-TC01｜Barra Residualization — Weighted SVD、NaN Mask、Shared Alignment 与 Benchmark

> 本地离线转存；内部页面引用已转换为相对路径。强制契约 LT-002 优先；当前实现与验收决策参阅根目录 AGENTS.md 和 acceptance/。

> Test Case 01。只使用本地 mocking data，未调用内部市场数据，尚未实测。前十节保存此前 Barra Residualization 讨论的完整算法、架构解释和性能估算；后续新增本地工程实施、Mock generator 与验收协议。必须遵守 [LT-002｜强制时间契约：DI shift、alpha_offset、整体 fallback、L1/L2/L3](LT-002_Temporal_Contract.md)。父设计：[LT-001｜LongTable Quant Engine — 完整架构与第一性原理 Building Blocks](LT-001_Architecture.md)。

这个案例非常合适。因为 Barra 正交涉及的核心计算不是时序计算，而是同一个横截面上，大量不同 Coverage 的 Alpha 共享同一组风险暴露矩阵。

我回顾了之前的 Barra WLS 缓存设计，以及 12 月 4 日更新的 [WLS Solver 工程实施契约](archive/references/WLS_Solver_Implementation_Contract.md)。这套算法可以基本完整地迁移到新的 LongTable 框架中。

而且这个案例恰好能够体现出新架构的核心优势：LongTable 负责数据对齐，Dense Block 负责数值计算，预分解与缓存机制负责消除重复计算。

# 一、复习之前的数学方案

假设某个交易日有：

- N=3000 只股票；
- p=60 个 Barra Exposure；
- M=400 个 Alpha；
- 每个 Alpha 有独立的 NaN Mask。

Barra Exposure 矩阵为 X，截面权重为 W。

首先对加权暴露矩阵做一次 Thin SVD：

$$
W^{1/2}X=U\Sigma V^\top
$$

提取业务定义所需的左奇异向量：

$$
Q=U_r,\qquad Q^\top Q=I_r
$$

这样我们不再需要对每一个 Alpha 重复分解原始 Barra 矩阵。

对于没有缺失的 Alpha：

$$
e=W^{-1/2}(I-QQ^\top)W^{1/2}y
$$

这个运算只涉及矩阵向量乘法，不再需要矩阵求逆或者 SVD。

但是，当 Alpha 存在缺失值时，情况有所不同。

## 1.1 对 SVD 基底取交集后，不再保持正交

| Stock | Barra Q 行 | Alpha y | Intersection |
| --- | --- | --- | --- |
| A | Q_A | 0.5 | Included |
| B | Q_B | NaN | Excluded |
| C | Q_C | 0.3 | Included |
| D | Q_D | -0.2 | Included |
| E | Q_E | NaN | Excluded |
| F | Q_F | 0.8 | Included |

QᵀQ=I，但 Q_IᵀQ_I≠I：裁剪股票行之后，需要恢复子样本上的投影。

设有效股票交集为 $\mathcal I$，取出对应的基底及加权 Alpha：

$$
z_{\mathcal I}=W_{\mathcal I}^{1/2}y_{\mathcal I}
$$

则正确的子样本投影为：

$$
G_{\mathcal I}=Q_{\mathcal I}^\top Q_{\mathcal I},\qquad h_{\mathcal I}=Q_{\mathcal I}^\top z_{\mathcal I}
$$

$$
c_{\mathcal I}=G_{\mathcal I}^{+}h_{\mathcal I}
$$

最终得到：

$$
\boxed{e_{\mathcal I}=y_{\mathcal I}-W_{\mathcal I}^{-1/2}Q_{\mathcal I}c_{\mathcal I}}
$$

其中 + 表示数学意义上的广义逆；实际计算实现不应在病态情形中直接对 Gram 矩阵使用伪逆，而应按既定数值秩规则选择稳定求解器。

这是我们之前讨论过的 NaN Mask Correction。

## 1.2 利用补集加速 Gram 计算

假设 Alpha 有 95% 的有效覆盖，只缺失 150 只股票。

记缺失股票的集合为 $\mathcal C$，则：

$$
\boxed{G_{\mathcal I}=G_0-Q_{\mathcal C}^\top Q_{\mathcal C}}
$$

其中 G₀=QᵀQ 可以预先计算。

这意味着构建 Gram 的时候，不需要处理 2,850 只有效股票，有可能只需要处理 150 只缺失股票。

| Gram 构建 | 参与的行数 |
| --- | --- |
| 直接计算有效集 | 2850 |
| 补集修正 | 150 |
| 构建 Gram 时参与计算的行数差异 | 19× 更少 |

这是理论上的 Gram 构建工作量差异，并非整个 Barra 运算的实测加速比。补集路径还必须通过数值稳定性检查。

新架构的任务，就是让上述计算机制可以高效处理任意 Coverage 的 LongTable，而不增加不必要的 Join、排序或者数据搬运。

# 二、在 LongTable 架构中如何组织数据

首先，Barra Exposure 必须被视为一组具有共同 Coverage 和时间语义的数据，而不是 60 个完全独立的数据源。

因此 Raw Data、预分解数据以及 Alpha Data 都可以使用 Row-long / Column-wide 的 Parquet。

## 2.1 三类数据资产

Raw Barra Exposure：

| Date | ID | Beta | Size | Value | … |
| --- | --- | --- | --- | --- | --- |
| T1 | 101 | 0.92 | 1.20 | -0.50 | … |
| T1 | 102 | 1.25 | 0.30 | 0.42 | … |
| T1 | 103 | 0.65 | -0.83 | 0.18 | … |

每日执行一次 Weighted SVD 得到 Barra Basis Asset：

| Date | ID | √w | Q1 | Q2 | … |
| --- | --- | --- | --- | --- | --- |
| T1 | 101 | 1.2 | 0.03 | 0.01 | … |
| T1 | 102 | 0.8 | -0.02 | 0.04 | … |
| T1 | 103 | 0.6 | 0.01 | -0.02 | … |

独立绑定 basis_id、Barra 版本、权重版本与缓存 G₀。

[当前实现及可运行示例](../quant_engine/operators/barra/README.md) 使用 `precompute_bases` 将每日完整截面写入单个 Parquet 文件。文件包含 Q、√w、加权设计及行范数，页脚记录实际 G₀、奇异值比例、秩和来源版本。L1 可按原始输入复用一致的基底，L2 的 `barra_neutralize_spec` 将当日 L1 矩阵与前两个交易日的基底组合。

默认 `finite` 纳入零值，`nonzero` 排除零值，`padding` 将缺失项补零后在完整风险截面投影。可按列分组或使用整组交集。求解前按各列有效样本的最大绝对值缩放，求解后恢复单位。非空样本数不超过基底秩时返回 `UNDERDETERMINED` 和全列 NaN。近共线的已认证残差以 `COLLINEAR_ZERO` 记录并精确置零。

Raw Alpha LongTable：

| Date | ID | Alpha A | Alpha B |
| --- | --- | --- | --- |
| T1 | 101 | 0.63 | 0.71 |
| T1 | 103 | -0.12 | null |
| T1 | 105 | 0.27 | -0.35 |

推荐的数据目录结构为：

```txt
lake/
├── barra/
│   ├── exposure/date=T1/*.parquet
│   ├── weight/date=T1/*.parquet
│   └── basis/date=T1/
│       ├── basis.parquet
│       ├── gram.npy
│       └── manifest.json
├── alpha/
│   └── raw/group_01/date=T1/*.parquet
└── residual/
    └── group_01/date=T1/*.parquet
```

其中 Barra Basis 每天生成一次，所有 Alpha 都引用同一个不可变版本。

特别需要注意，Barra Basis 必须作为完整的截面资产读取，不能将不同日期的 Q 按股票分别做 as-of join。

因为不同日期的 SVD 基底并不拥有相同的坐标定义，即便是编号相同的 Q1，也不一定代表同一个方向。

# 三、Alignment Engine 如何最高效地求交集

这个问题实际上比一般性的 As-of Join 简单很多。

在 Daily Barra 正交中，一旦交易日和 PIT 版本已经确定，剩下的就是：

$$
\text{Instrument ID}\longrightarrow\text{Row Position}
$$

所以这是一个 Exact Alignment 问题，而不是需要反复进行 SQL Join 的问题。

## 3.1 建立当日局部坐标系

| Barra Position | ID |
| --- | --- |
| 0 | 101 |
| 1 | 102 |
| 2 | 103 |
| 3 | 104 |
| 4 | 105 |

| Alpha Position | ID |
| --- | --- |
| 0 | 101 |
| 1 | 103 |
| 2 | 105 |

Exact Gather Mapping：

| ID | 101 | 102 | 103 | 104 | 105 |
| --- | --- | --- | --- | --- | --- |
| Source Row | 0 | -1 | 1 | -1 | 2 |

-1 表示 Alpha 数据源不存在对应的股票记录。

如果两个输入都按照 instrument_id 排序，可以使用线性 Merge，一次生成整个 Alpha 数据源的 Gather Map。

$$
T_{\mathrm{alignment}}=O(N_{\mathrm{Barra}}+N_{\mathrm{Alpha}})
$$

假设这个 Alpha 文件包含 400 个字段，那么上述 Mapping 只计算一次，而不是计算 400 次。

内部可以表达成：

```py
gather_map = align_exact(
    anchor_ids=barra.asset_ids,
    source_ids=alpha.asset_ids,
)

Y = gather_columns(
    alpha.values,
    gather_map,
    fill_value=np.nan,
)
```

Y 是一个临时生成的当日 N_t×M Dense Block。

这里有一个非常重要的思想：

**虽然我们在存储层废弃了 Days × Tickers 矩阵，但是在每天的计算任务内部，重新建立了一个局部的 Tickers × Alphas 矩阵。**

它的行数每天都可以不同，不会带来跨日期矩阵形状对齐问题。

# 四、进一步将 Alpha 按照 NaN Mask 分组

这是比单独进行 SVD 预分解更进一步的优化。

例如我们有 6 个 Alpha：

| Stock | A | B | C | D | E | F |
| --- | --- | --- | --- | --- | --- | --- |
| 101 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 102 | NaN | NaN | ✓ | ✓ | ✓ | ✓ |
| 103 | ✓ | ✓ | ✓ | ✓ | NaN | NaN |
| 104 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| 105 | NaN | NaN | ✓ | ✓ | ✓ | ✓ |
| 106 | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| Mask | 1 | 1 | 2 | 2 | 3 | 3 |

6 个 Alpha 只有 3 种不同的有效样本集合，因此只需要准备 3 组投影算子。

对同一组 Mask 内的 Alpha：

$$
G_{\mathcal I}=Q_{\mathcal I}^\top Q_{\mathcal I}
$$

是完全相同的。

我们可以将它们合并成一个矩阵：

$$
Y_{\mathcal I}=[y_1,y_2,\ldots,y_k]
$$

然后批量计算：

$$
H_{\mathcal I}=Q_{\mathcal I}^\top W_{\mathcal I}^{1/2}Y_{\mathcal I}
$$

$$
G_{\mathcal I}C_{\mathcal I}=H_{\mathcal I}
$$

$$
E_{\mathcal I}=Y_{\mathcal I}-W_{\mathcal I}^{-1/2}Q_{\mathcal I}C_{\mathcal I}
$$

这实际上将原来的多个独立 Least Squares Problem，变成了一个 Multiple Right-Hand-Side Linear System。

它比单独进行 400 次回归更容易吃到 BLAS 的矩阵乘法性能红利。

Mask 本身可以使用 bitset 表达。

对于 3,000 只股票，一个 Mask 只需要：

$$
3000/8=375\text{ bytes}
$$

400 个 Mask 的 packed payload 加起来只有 150 KB。

这个成本非常低，因此完全可以在当天计算开始时自动识别全部 Mask Group。因子分解缓存则绑定完整基底身份和精确 Mask 内容。

# 五、我认为还可以做的一次重要优化：消除重复的 Gather

即使我们按照 Mask 分组，如果每个 Group 都需要复制一份 Q_I，依然存在额外的内存搬运成本。

对于高 Coverage 的 Alpha，我建议采用 Masked Dense GEMM。

## 5.1 将全部 Alpha 一次性计算 H

先建立：

$$
Z=W^{1/2}Y
$$

将缺失位置在计算缓冲区中临时置零：

$$
Z^0_{ij}=\begin{cases}Z_{ij},&(i,j)\text{有效}\\0,&\text{其他情况}\end{cases}
$$

那么：

$$
\boxed{H=Q^\top Z^0}
$$

对于第 j 个 Alpha，因为无效行在 Z⁰ 中为零，所以：

$$
H_j=Q_{\mathcal I_j}^\top z_{\mathcal I_j}
$$

这与真正取交集之后计算的 RHS 在精确算术下完全相同。

60×3000 Qᵀ 乘 3000×400 Z⁰（缺失位置临时置零） = 60×400 H。一次 GEMM 获得全部 Alpha 的 RHS。

注意：这里将 NaN 置零并不是将缺失 Alpha 当作零值参与回归。缺失股票仍然从各自的 Gram 和有效样本定义中排除，计算之后也不会输出这些位置的残差。

## 5.2 分组 Solve，再统一计算投影

对每一个 Mask Group 单独计算：

$$
G_g C_g=H_g
$$

如果属于可通过数值验证的快路径，则将各组的 C_g 拼成完整的系数矩阵 C。

最终：

$$
E^0=Y-W^{-1/2}QC
$$

再将不属于有效交集的位置恢复成 NaN。

整个运算的核心变成：

```py
Z = np.where(valid_mask, sqrt_w[:, None] * Y, 0.0)

H = Q.T @ Z

for group in mask_groups:
    G = build_masked_gram(Q, G0, group.mask)
    C[:, group.columns] = solve(G, H[:, group.columns])

E = Y - (Q @ C) / sqrt_w[:, None]

E[~valid_mask] = np.nan
```

这是数学示意代码。实际实现必须包括数值秩判断、证书检查和 SVD 回退；不能将这里的 solve() 直接理解为无条件执行 np.linalg.solve()。

如果某个 Group 的 Gram 病态，应当直接使用该组子样本上的稳定 SVD 投影计算残差，而不必强制进入共享的系数矩阵快路径。

## 5.3 根据 Coverage 选择不同的计算布局

| Coverage 情形 | 推荐路径 |
| --- | --- |
| 完整覆盖 | 直接共享全截面投影 |
| 高覆盖 | Dense GEMM + 补集或直接 Gram |
| 中度覆盖 | Mask Group + Direct Gram |
| 高度稀疏 | Compact Gather + Local Matrix |
| 秩亏或病态 | 稳定 SVD 等验证后的回退路径 |

这也是新框架为什么需要同时支持 Columnar Block 和 Dense Block 的原因。

不同 Coverage 的 Alpha 不应该被强迫执行同一种物理计算计划。

# 六、整体执行流程

现在可以将这个运算完整地映射到我们刚才讨论的新架构。

```mermaid
flowchart TD
 A["Barra Basis Parquet: Q, sqrt(w), G₀"] --> C["Daily Alignment: Exact Join · Shared Gather Map"]
 B["Alpha Parquet: ID · Alpha 1…400"] --> C
 C --> D["Mask Analysis: Packed Mask · Grouping"]
 D --> E["Batch RHS: H = QᵀZ⁰"]
 E --> F["Full Mask Solver"]
 E --> G["Complement Mask Solver"]
 E --> H["Direct / SVD Mask Solver"]
 F --> I["Residual Block: E · Restore Mask"]
 G --> I
 H --> I
 I --> J["Numerical Verification: Orthogonality · Rank · PIT"]
 J --> K["Residual Parquet: Date · ID · Residual 1…400"]
```

整个流程中：

- Polars 负责一次读取和列投影。
- Alignment Engine 负责构建整数索引。
- NumPy / BLAS 负责批量矩阵运算。
- Mask Solver 负责数值路径选择。
- Dask 负责不同日期、不同 Alpha Group 的并行调度。

不需要 Polars 负责全部数值运算，也不需要 Dask 参与每一次矩阵乘法。

# 七、可以节省多少计算量？

假设：

- 3,000 只股票；
- 60 个有效 Barra 基方向；
- 400 个 Alpha；
- Alpha Coverage 为 95%；
- 400 个 Alpha 共有 20 种不同 Mask。

定义 K 为不同 Mask 的数量。

如果每个 Alpha 都单独构建 Gram Matrix：

$$
T_{\mathrm{naive}}\sim O(MNp^2)
$$

如果采用共享预分解、Mask Group 和补集修正：

$$
T_{\mathrm{optimized}}\sim O(NpM+K|\mathcal C|p^2+Kp^3+p^2M)
$$

上述估计假定每日公共基和 G₀ 已经预计算完成，且各组均适用快速求解路径。

原 Gram 计算量模拟器：N=3000，p=60，M=400，coverage∈\[10%,100%\]，组数 K∈\[1,400\]，n=round(N×coverage)。

| 方法 | 可复算乘积项公式 | 默认 95%、20组 |
| --- | --- | --- |
| 每个 Alpha 直接计算 | M n p² | 4,104,000,000 |
| Mask 分组后直接计算 | K n p² | 205,200,000 |
| Mask 分组 + 理想补集路由 | K min(n,N-n) p² | 10,800,000 |
| Gram 构建理论工作量降幅 | 1 - hybrid/direct | 99.74% |

仅计算 Gram 构建中的乘积项数量，不包含 SVD、线性求解、RHS、投影、I/O 和验证开销，也不代表补集路径必然能通过数值验证。

在默认参数下，Gram 部分的工作量从约 41 亿个乘积项下降到约 1,080 万个乘积项。

但是批量计算 RHS 和拟合值依然需要约 1.44 亿个乘积项。

因此，当优化做到一定程度以后，真正的性能瓶颈就会从重复回归转变为：

1. Parquet I/O。
2. Dense GEMM。
3. 数据转换及内存搬运。
4. 数值验证。

这才是我们希望看到的性能形态。

## 内存成本

使用 float64：

| 内存对象 | 规模 | 空间 |
| --- | --- | --- |
| Barra Q | 3000 × 60 | 1.44 MB |
| Alpha Y | 3000 × 400 | 9.60 MB |
| Residual E | 3000 × 400 | 9.60 MB |
| G₀ | 60 × 60 | 28.8 KB |
| H | 60 × 400 | 192 KB |
| Packed Mask | 3000 × 400 bits | 150 KB |

这说明一个完整的日频计算 Block，其核心数组的内存要求只有几十 MB，完全没有必要把十年历史的 Barra 和 Alpha 一次性加载到内存中。

# 八、在 Dask 中如何实现时间分片

Barra Residual 是一个非常理想的时间并行算子，因为它没有跨日数值状态依赖。

$$
E_t=F(Q_t,W_t,Y_t)
$$

不同交易日之间天然独立（正常 fresh 计算；新增 fallback 契约要求前一产物依赖或先确定合法回退来源）。

| Worker | 日期块 | 计算 |
| --- | --- | --- |
| 1 | T1、T2 | Read Day → Align → Solve → Write Day |
| 2 | T3、T4 | Read Day → Align → Solve → Write Day |
| 3 | T5、T6 | Read Day → Align → Solve → Write Day |

这里将多个独立交易日合并成一个物理 Task，减少 Dask 调度开销。不需要 Halo，也不需要跨 Worker 共享递推状态。

我比较推荐的实现方式：

```py
@dask.delayed
def residualize_date_block(dates, alpha_group, snapshot):
    for date in dates:
        barra = load_barra_basis(date, snapshot)
        alpha = scan_alpha(date, alpha_group, snapshot)
        Y = align_to_basis(barra, alpha)
        residual = residualize_batch(
            Q=barra.Q,
            sqrt_w=barra.sqrt_w,
            G0=barra.G0,
            Y=Y,
        )
        validate_and_stage(date, residual)
    return output_manifest
```

第一版可以测试 20–60 个交易日作为一个 Dask Task。

如果同一天有非常大量的 Alpha，再考虑将 Alpha 分组作为第二并行维度。

但优先保证一个任务内能够复用同一天的 Barra Basis，避免 400 个 Alpha 产生 400 次文件读取。

# 九、Full History 和 Incremental 如何保证一致性？

这个算子相比 Rolling Operator 要容易得多，因为它不存在递推状态。

Full History：

```py
for date in historical_dates:
    residualize_day(date)
```

Incremental：

```py
residualize_day(today)
```

只要固定以下输入，就可以保证数学上的一致性：

- Barra Basis Version。
- 权重与 Universe Version。
- Alpha Input Version。
- Mask Policy。
- Rank Policy。
- Numerical Kernel Version。

不过有两个重要的边界。

## 9.1 缓存不能改变数学定义

Worker 的 Mask Cache 是否命中，只应该影响耗时，而不应该影响结果。

如果要求逐位一致，还需要固定直接 Gram、补集 Gram 和回退路径的选择规则，并控制 GEMM 的批次组织与浮点归约方式。否则单条 Alpha 增量运算与 400 条 Alpha 批量运算可能存在浮点舍入差异。

## 9.2 SVD 之后的数值秩定义必须统一

在精确算术下，只要保留完整的业务所需列空间，原始 Barra Exposure 与 Q 基底在任意相同行子集上具有相同列空间。

但是，基于原始 Exposure 奇异值的截断规则，与基于 Q_I 奇异值的截断规则，在病态样本上不一定等价。

之前 12 月 4 日的工程契约已经特别讨论了这个问题，包括补集 Gram 的数值消减、病态矩阵回退、独立残差验证等。

因此新的 LongTable 框架应该直接复用已有的 WLS Solver 数值契约，而不是因为更换数据存储模式就重新定义 Barra 正交语义。

# 十、如何抽象成通用 Building Blocks

Barra 正交案例可以反过来验证我们的整个框架设计。

| 通用模块 | 在 Barra 正交中的具体实现 |
| --- | --- |
| Temporal Engine | 选择合法 PIT Barra 截面 |
| Anchor Index | 当日 Barra 证券轴 |
| Alignment Engine | ID → Row Position |
| Dense Block | 当日 Tickers × Alphas |
| Mask Engine | 识别有效交集与共同 Coverage |
| Prepared Operator | 预分解 Q、G₀ |
| Masked Operator | 子样本 Gram 修正 |
| Batch Solver | Multiple RHS |
| Dask Runtime | 跨交易日并行 |
| Parquet Writer | 一次 I/O 输出多个 Residual |

这里我还会在之前的框架中新增一个重要的 Operator 类别：

Prepared Cross-sectional Operator（预分解型横截面算子）。

```py
class PreparedCrossSectionalOperator:
    def prepare(self, context):
        """建立公共截面数据和数值分解。"""
    def specialize(self, prepared, mask):
        """根据有效股票集合修正预计算结果。"""
    def apply_batch(self, specialized, Y):
        """批量处理具有共同 Mask 的输入。"""
    def verify(self, inputs, outputs):
        """验证数学及数据契约。"""
```

这个抽象不仅可以用于 Barra 正交，还可以推广至：

- 行业中性化；
- 横截面 WLS Regression；
- Beta Neutralization；
- 多 Alpha 的公共风险子空间投影；
- 共享设计矩阵的多 Label 回归。

我的结论：

对于这个测试案例，我不认为迁移到 LongTable 之后必然存在明显的计算性能损失。

原因是我们只在 I/O 边界采用 LongTable，在当日计算过程中仍然使用原有的高效 Dense Matrix 运算，同时新增了 Shared Alignment、Mask Grouping、Multiple RHS 和共享 Basis 缓存这几项优化。

最值得采用的执行链路是：

**Daily Parquet → Shared Gather Map → Mask Group → Prepared WLS → Batched GEMM → Daily Parquet**

其中 Masked Dense GEMM 和自动 Coverage 路由是我在原有预分解设计基础上增加的两项优化提议，尚未实际测试端到端性能。

我建议将 Barra Residualization 作为新框架的第一个 Benchmark Case。它足够简单，可以精确验证正确性，同时又包含了我们最希望验证的数据对齐、预计算复用、数值内核、批量 I/O 和 Dask 时间并行五个核心机制。

# 十一、本地 Mocking Data 开发合同（新增）

## 11.1 业务语义冻结

每个 DI 的 raw_data_day = prev_td(DI,1)，按照 Barra Exposure 和 Weight 源各自的 DI shift back days 解析合法文件，验证共同 PIT 截面与版本，产出一个不可混拼的 basis_id。不同权重定义需要不同 Basis。原始 Alpha 属 L1（若只消费固定上游），Barra 正交可作为其内置变换；若单独消费已发布 L1 Alpha 则为依赖节点，同 use_day 读取、不可二次 shift。任何应存在的上游最新文件缺失，按 LT-002 整组 fallback，不计算混日期的新残差。

共同基底制作时，剔除业务无效股票、缺少任意必需 Exposure 或零权重的股票；负权重、inf、重复 ID 直接拒绝。每个 alpha 有自己的有效集合 I=公共合法证券轴∩alpha 实际有限观测。不要 inner join 所有 Alpha 列后改变样本。输出按声明的 Alpha anchor（例如原始 Alpha ID）保留完整 key，非交集 null；存储层明确区分源 null 与 solver failure。

## 11.2 生成模拟数据

固定随机 seed=261217；每个 date 使用 SeedSequence(\[seed, day_index\])，生成顺序不影响数据，按日写 Parquet。纯合成日历只排除周末，真实开发传入交易日列表。先测试 5–20 日小数据，再扩展；避免直接生成数十 GB。

```yaml
experiment:
  seed: 261217
  profiles:
    tiny: {days: 5, n: 12, p: 3, m: 6, mask_groups: 3}
    dev: {days: 60, n: 1000, p: 30, m: 64, mask_groups: 8}
    realistic: {days: 252, n: 3000, p: 60, m: 400, mask_groups: 20}
    full_scale: {days: 2520, n: 3000, p: 60, m: 400, mask_groups: 20}
  coverage: [0.1, 0.5, 0.8, 0.95, 0.99, 1.0]
  mask_cases: [shared, independent, high_leverage_missing, empty, rank_deficient]
  workers: [1, 4, 8, 16]
  shard_days: [1, 20, 60]
  threads_per_worker: controlled
  dtype: float64
```

生成代码草案（实现者保存为 [generator.py](http://generator.py)；此处未执行）：

```py
import numpy as np
import polars as pl
from pathlib import Path

def mock_day(root, day, day_index, n=3000, p=60, m=400,
             groups=20, coverage=.95, seed=261217):
    rng = np.random.default_rng(np.random.SeedSequence([seed, day_index]))
    ids = np.sort(rng.choice(np.arange(n*3), size=n, replace=False))
    # cross-sectional factors + modest correlations
    x = rng.normal(size=(n, p))
    x[:, 0] = 1.0  # intercept-like exposure
    if p > 2:
        x[:, 2] = .6*x[:, 1] + .8*x[:, 2]
    w = np.exp(rng.normal(0, .6, n))
    b = rng.normal(size=(p,m))/np.sqrt(p)
    y = x @ b + rng.normal(0,.3,size=(n,m))
    masks = []
    for g in range(groups):
        i = rng.choice(n, size=int(round(n*coverage)), replace=False)
        mask = np.zeros(n, dtype=bool); mask[i] = True
        masks.append(mask)
    for j in range(m):
        y[~masks[j % groups],j] = np.nan
    def write(name, frame):
        path=Path(root)/name/f"date={day}"
        path.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path/f"{day}.parquet")
    write("barra/exposure", pl.DataFrame({"date":[day]*n,
        "instrument_id":ids, **{f"x_{k:02d}":x[:,k] for k in range(p)}}))
    write("barra/weight", pl.DataFrame({"date":[day]*n,"instrument_id":ids,"w":w}))
    order = rng.permutation(n)
    write("alpha/raw", pl.DataFrame({"date":[day]*n,"instrument_id":ids[order],
        **{f"alpha_{j:03d}":y[order,j] for j in range(m)}}))
```

正常实验，生成 signed row order/coverage；另复制 profile 产生独立 masks、整行缺失、额外无 Barra 的资产、新上市/退出、不同权重跨度、精确共线/近共线、单行业被整组删掉、高 leverage 补集、空组与 n_I \< r，故意重复键/inf/负权重测试拒绝。制造 raw partition 缺失、迟到、历史修订及不完整 manifest。改变随机 seed 验证而非仅一次 seed。

## 11.3 独立 Reference 与发布门控

参考原始业务 WLS（不通过缓存 Q）：

```py
def ref_raw(x, w, y, valid, rcond=1e-12):
    s = np.sqrt(w[valid])
    a = s[:, None] * x[valid]
    z = s * y[valid]
    u, sig, vt = np.linalg.svd(a, full_matrices=False)
    keep = sig > rcond * sig[0] if sig.size else np.zeros(0,bool)
    u = u[:,keep]
    r = z-u@(u.T@z)
    out = np.full_like(y, np.nan, dtype=np.float64)
    out[valid] = r/s
    return out
```

必须明确：既有 12-04 strict contract 的数值秩是缓存 Q_I 上的 sigma > 1e-12 sigma_max(Q_I)，而 ref_raw 是原 SX_I 上的阈值，两者可能不等价。主要验收另用对 Q_I 的直接 SVD（非 Gram），原始 SX_I 对照单独报告。普通良态、完整列空间场景应一致；人为近阈值、删行业、旋转弱方向对照必须区分数学列空间与数值秩。不要通过改变 rank cutoff、权重、有效样本或加 ridge 掩盖问题。完全零设计/空 mask 有独立状态；病态不自动判作零设计。

复用之前 WLS Solver Contract 的 direct-first / certified complement / certified SVD / high-precision quarantine；G₀ 存储实际 QᵀQ，不盲用单位阵。Complement cancellation 及漏失高 leverage 方向需审计；Gram 正规方程会平方条件数，必要时直接 SVD，临界谱用高精度或拒绝。快路径是否可发布以独立 verifier 判定而非仅检查 solver 成功。缓存内 Q、sqrt_w、G₀ 和顺序绑定，mask key 为 basis_id + exact packed mask + rank/tolerance/solver/layout/dtype policy；跨日期、股票顺序、权重版本禁止复用。

验收初始误差预算（沿用旧离线设计，真实业务需批准）：

$$
\frac{\lVert r-r^*\rVert_2}{\max(\lVert z\rVert_2,10^{-30})}\le10^{-8},\quad
\frac{\lVert e-e^*\rVert_2}{\max(\lVert y\rVert_2,10^{-30})}\le10^{-8}
$$

检查归一化 Q_Iᵀr 的残差、原 SX 风险残暴露、rank 合同及原权重单位的误差，不能把很小的最优残差当作唯一分母。原合同允许研究模式声明浮点容差；生产严格 Numerical Exact 需固定计算顺序、批次和后端再验。所有异常返回明确状态，不能将不可证数值解静默作为 null。

## 11.4 Test matrix

| Case | 断言 |
| --- | --- |
| B01 full mask | 对直接 SVD WLS 一致；全覆盖 Q 快路验证正交缺陷 |
| B02 两个 Alpha 同 mask | factor prepare 次数 1，RHS 两列 |
| B03 A/B 不同 mask | 不误用共同交集；输出 coverage 和 mask 完全匹配 |
| B04 dense 95% | direct 与允许的 complement route 对照 |
| B05 sparse 10% | compact kernel；不做无必要的大矩阵 gather |
| B06 leverage / ill-conditioned | 稳定 SVD 或 quarantine；不伪逆 Gram 强行发布 |
| B07 n_I\<r、空 mask、零设计 | rank/EMPTY/EXACT_ZERO 明确状态 |
| B08 ticker 乱序、额外/缺失行 | exact map 一次构建；无错位，duplicates 拒绝 |
| B09 PIT/DI shift/fallback | T-01–T-14；整个 Basis 不逐票前填；整条 Alpha 回退 |
| B10 cache off/on、版本变化 | 数值一致；basis_id 或权重改变必须 miss |
| B11 1/4/8 workers、20/60 shards | frozen snapshot 下 full/incremental、重启逐日验收 |
| B12 写盘、重试 | parquet round trip 保留 key、NaN、精度与 provenance；无半成品可见 |

增加最小手算反例：三只股票 Q=(1,1,1)ᵀ/√3，前两只有效 y=(1,3)，w=1。直接使用 Q_I Q_Iᵀ 会减去 4/3，残差 (-1/3,5/3)，不满足中性；正确 G_I=2/3 后减去 2，残差=(-1,1)。

# 十二、Benchmark 与性能预期（新增）

比较四个公平路径：B0 每 alpha 原始子样本直接 SVD/WLS（reference，含 raw parquet I/O）；B1 每日预分解 Q + 逐列 direct Gram/SVD；B2 shared map + mask group + multiple RHS；B3 dense GEMM + validated complement/direct routing；B4 B3+Dask 日期块。各组输出同一合同，基准独立参考不要混入生产计时；分开 warm/cold、是否提前预分解，报告 fallback/failed 率。所有路径包括读入、解码、对齐与写回，另外记录纯内核计时。

性能预期不是承诺：对默认 N=3000,r=60,M=400,K=20,95% 覆盖，重复 Gram 4.104B→10.8M 项（理想补集）；H+QC 144M 项，求解和证书开销另计。每日 basis Q 约 1.44MB，Y/E 各 9.6MB，Z 和中间数组、Arrow、临时缓冲、RSS 另计。旧 solver 实验 41.86ms 不是本机或端到端 SLA；先在用户设备记录分层 P50/P95 和全历史吞吐。建议开发目标 warm fast path 相对 B1/B0 不复算公共基、source scan 按唯一源/日/组最多一次，共用 mask factor 一次；当日 residual kernel 以实测确定预算，不因追求毫秒数牺牲正确性。

结果 CSV 字段：scenario, date, seed, n, r, m, coverage, unique_masks, route, workers, shard_days, cold_warm, parquet_reads, bytes_read, scan_ms, align_ms, basis_ms, gram_ms, rhs_ms, solve_ms, verify_ms, write_ms, elapsed_ms, peak_rss_mb, fallback_count, quarantine_count, relative_weighted_err, relative_raw_err, rank_agreement, parity_pass, snapshot_id。每个场景多次重复，记录 P50/P95；失败也计入，不能只报 fast path。

本地实现：

```txt
quant_engine/operators/barra/{basis,kernel,operator,config}.py   # Barra L1 算子：基、路线、B0..B3
quant_engine/eval/barra/{pipeline,evaluate,acceptance}.py        # B4 Dask 日期块、误差/路线表、计时与验收
quant_engine/{book,chain,benchmark}.py                           # 多组 Alpha、组合链、日更延迟基准
configs/barra/{tiny,dev,realistic}.yaml                          # 全部运行参数（YAML，加载时校验）
tests/barra/
results/barra/<profile>/ 与 results/{timings.csv, correctness.csv, run_manifest.json, REPORT.md}
```

执行入口（同一 CLI，参数全部来自 YAML）：

```bash
python -m quant_engine mock -c configs/mock/tiny.yaml
python -m quant_engine barra residualize -c configs/barra/tiny.yaml
python -m quant_engine barra dump -c configs/barra/tiny.yaml
python -m quant_engine barra evaluate -c configs/barra/dev.yaml       # 误差表、路线表、B0..B4 计时
python -m quant_engine acceptance -c configs/acceptance/dev.yaml     # 全部必选项，含 B01..B12
python -m quant_engine.acceptance --case barra --profile dev           # 仅 Barra 案例 B01..B12
python -m quant_engine benchmark -c configs/benchmark/dev.yaml         # 单日增量更新延迟与 Dask 扩展
```

全部小样本 correctness 与异常测试通过后才扩大规模，再开启 Dask。禁止本案例使用真实数据或访问生产仓库。
