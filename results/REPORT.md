# LongTable Quant Engine benchmark and acceptance report

**Research gate passed at `6fa4c3a` · 19 December 2026 (Taipei).** All 61 mandatory IDs and 23 Critical reproductions passed. Strict production approval remains withheld.

On Linux, a one-day update of 1,000 alphas in 200 groups took **1,368.30 ms** at the median after one committed day and **1,914.32 ms** after 60. The fastest measured Dask daily configuration took **841.94 ms** with 8 workers and `per_worker` tasks. These updates measure the Barra book. The combined chain includes Ridge and is measured separately.

The fastest 300-day Barra run by median used eight workers with 60-day shards (18.87 s). Four Dask threads led at all three large K values. The single-process baseline varied substantially between repeats, so these rankings apply to this run. The 2,520-day Ridge pipeline took 144.57 s cold and 128.61 s sharded.

## Scale and measurement conditions

Tiny and Dev ran locally on Apple M6, 12 logical CPUs, 32 GiB, Python 3.13.18 and Accelerate. Realistic, the large cases, full-scale pass and grid ran on Linux with a Threadripper PRO 5965WX, 24 cores, 48 logical CPUs, 220 GiB, Python 3.13.13 and OpenBLAS. Each comparison stays on one machine. Concurrent jobs shared the Linux host and disk. Each sweep used an eight-logical-CPU affinity set. BLAS and Polars were limited to one thread per process, shared across Dask threads.

The 198 tracked inputs outside `results/` on Linux matched the measured revision byte for byte. Both hosts used NumPy 2.5.5, SciPy 1.18.1, Polars 2.2.0, PyArrow 26.0.1 and Dask/Distributed 2026.11.0. Synthetic inputs only. Seeds were 261217 for Barra, 261218 for Ridge and TC03, and 261219 for the access grid and TC04. Runner model unverified.

| Profile | Barra days × N × p × alphas | Ridge days × N × K | Combined days |
|---|---|---|---|
| Tiny | 8 × 12 × 3 × 6 | 16 × 6 × 3 | 16 |
| Dev | 60 × 1,000 × 30 × 64 | 760 × 64 × 20 | 760 |
| Realistic / large | 300 × 3,000 × 60 × 400 | 2,520 × 3,000 × 100 | Unconfigured |

The large Barra profile uses 60 risk columns, 20 mask groups and 95% coverage. The large YAML overrides Barra’s 252 days to 300. B01–B08 sample the first ten and every 30th day for expensive checks. The large Ridge oracle samples three fits per tested series, 60 contribution days per scenario and two predictions per sampled model. Engine histories run in full. Ridge uses a five-day label, six-session gap, 512-day warmup, quarterly refits and expanding plus rolling windows of 252 days in Dev and 512 in Realistic. Tiny uses its short test clock.

**Additional full-scale Barra pass.** B3 processed 2,520 base days at the same large density in 1,852.0 s of engine time. All days were fresh, with 7,560 partition reads and 2,520 basis builds. This is a single CLI pass without an independent full-scale oracle.

Times are milliseconds unless stated. P50 and P95 use linear interpolation over timed runs only. Cold stores may have warm OS pages. Bytes are logical file or projected reads. The configured machine-time limits reduce large Barra to three repeats, large Ridge to one observation without warmup, sweep and large backfill to two repeats, and grid routes to three. Small samples describe these runs only.

## Single-day incremental update latency

Each repetition starts from a copy of the same committed history. Copying is untimed. The fresh CLI includes interpreter startup. Dask cluster startup is separate. The shared day plan fuses requests before group evaluation.

### Realistic · 200 × 5

| Execution | History | Workers | Runs | P50 | P95 | Scheduling P50 | Cluster start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared_day | 1 | 1 | 5 | 1368.3 | 1532.44 | — | — |
| shared_rings | 1 | 1 | 5 | 1800.53 | 2027.23 | — | — |
| independent | 1 | 1 | 5 | 3013.48 | 3181.96 | — | — |
| fresh_process | 1 | 1 | 5 | 1812.96 | 2184.85 | — | — |
| dask per_group | 1 | 1 | 5 | 7031.76 | 7458.44 | 272.74 | 346.3 |
| dask per_worker | 1 | 1 | 5 | 2115.62 | 2456.87 | 5.96 | 346.3 |
| dask per_group | 1 | 4 | 5 | 2319.47 | 3103.24 | 99.83 | 335.4 |
| dask per_worker | 1 | 4 | 5 | 1037.25 | 1307.58 | 7.96 | 335.4 |
| dask per_group | 1 | 8 | 5 | 2122.77 | 2527.88 | 89.42 | 353.8 |
| dask per_worker | 1 | 8 | 5 | 841.94 | 879.08 | 23.83 | 353.8 |
| shared_day | 60 | 1 | 5 | 1914.32 | 2263.51 | — | — |
| shared_rings | 60 | 1 | 5 | 1999.32 | 2014.06 | — | — |
| independent | 60 | 1 | 5 | 3944.62 | 4888.13 | — | — |

Independent raw WLS maximum relative errors were 3.25e-15 raw and 3.26e-15 weighted. Same-path bitwise gate PASS.

### Dev · 200 × 5

| Execution | History | Workers | Runs | P50 | P95 | Scheduling P50 | Cluster start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared_day | 1 | 1 | 5 | 346.96 | 381.64 | — | — |
| shared_rings | 1 | 1 | 5 | 346.42 | 443.0 | — | — |
| independent | 1 | 1 | 5 | 522.15 | 543.71 | — | — |
| fresh_process | 1 | 1 | 5 | 513.22 | 518.58 | — | — |
| dask per_group | 1 | 1 | 5 | 1182.75 | 1218.48 | 79.52 | 240.3 |
| dask per_worker | 1 | 1 | 5 | 340.63 | 361.66 | 2.7 | 240.3 |
| dask per_group | 1 | 4 | 5 | 599.82 | 732.6 | 44.29 | 256.0 |
| dask per_worker | 1 | 4 | 5 | 257.68 | 281.5 | 13.69 | 256.0 |
| dask per_group | 1 | 8 | 5 | 506.3 | 562.43 | 39.64 | 419.6 |
| dask per_worker | 1 | 8 | 5 | 329.27 | 420.76 | 16.4 | 419.6 |
| shared_day | 20 | 1 | 5 | 416.91 | 531.28 | — | — |
| shared_rings | 20 | 1 | 5 | 391.17 | 403.86 | — | — |
| independent | 20 | 1 | 5 | 532.87 | 593.12 | — | — |
| shared_day | 60 | 1 | 5 | 375.79 | 525.3 | — | — |
| shared_rings | 60 | 1 | 5 | 362.11 | 429.15 | — | — |
| independent | 60 | 1 | 5 | 527.06 | 568.92 | — | — |

Independent raw WLS maximum relative errors were 3.45e-15 raw and 3.42e-15 weighted. Same-path bitwise gate PASS.

### Tiny · 8 × 3

| Execution | History | Workers | Runs | P50 | P95 | Scheduling P50 | Cluster start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| shared_day | 1 | 1 | 5 | 9.25 | 9.33 | — | — |
| shared_rings | 1 | 1 | 5 | 8.95 | 9.22 | — | — |
| independent | 1 | 1 | 5 | 11.22 | 11.77 | — | — |
| fresh_process | 1 | 1 | 5 | 166.38 | 200.54 | — | — |
| dask per_group | 1 | 1 | 5 | 30.77 | 34.77 | 18.37 | 165.8 |
| dask per_worker | 1 | 1 | 5 | 14.65 | 16.43 | 4.87 | 165.8 |
| dask per_group | 1 | 4 | 5 | 17.86 | 20.38 | 7.41 | 174.8 |
| dask per_worker | 1 | 4 | 5 | 15.64 | 17.94 | 5.99 | 174.8 |
| shared_day | 4 | 1 | 5 | 10.15 | 10.81 | — | — |
| shared_rings | 4 | 1 | 5 | 9.2 | 9.51 | — | — |
| independent | 4 | 1 | 5 | 11.64 | 11.96 | — | — |

Independent raw WLS maximum relative errors were 1.14e-15 raw and 1.13e-15 weighted. Same-path bitwise gate PASS.

### Where the fixed overhead comes from

Single process with shared day reads. Each entry is the median of five exclusive stage times. Stage medians need not add to median wall time. Both committed histories use the same 200 × 5 layout at scale.

| Stage | tiny 1d | tiny 4d | dev 1d | dev 20d | dev 60d | realistic 1d | realistic 60d |
| --- | --- | --- | --- | --- | --- | --- | --- |
| open | 1.27 | 1.41 | 39.24 | 48.38 | 39.43 | 90.63 | 100.45 |
| prepare | 0.57 | 0.63 | 14.49 | 21.13 | 15.76 | 60.31 | 67.3 |
| plan | 0.13 | 0.16 | 2.99 | 3.75 | 3.06 | 9.83 | 13.54 |
| preflight | 0.48 | 0.48 | 10.2 | 10.54 | 9.84 | 23.91 | 25.19 |
| read | 1.37 | 1.5 | 37.49 | 53.54 | 37.82 | 164.74 | 172.32 |
| align | 0.15 | 0.17 | 4.69 | 6.13 | 4.62 | 17.49 | 26.87 |
| kernel | 1.91 | 2.11 | 126.95 | 152.49 | 125.12 | 736.06 | 931.43 |
| frame | 0.28 | 0.34 | 10.06 | 12.47 | 10.48 | 40.4 | 63.87 |
| write | 1.16 | 1.41 | 42.53 | 54.55 | 41.91 | 130.66 | 207.53 |
| verify | 0.33 | 0.34 | 9.2 | 13.1 | 8.98 | 24.83 | 47.31 |
| commit | 0.93 | 1.01 | 24.05 | 24.18 | 32.7 | 25.1 | 29.81 |
| fsync | 0.03 | 0.04 | 0.1 | 0.11 | 0.1 | 7.17 | 18.21 |
| receipt_index | 0.1 | 0.12 | 1.07 | 2.71 | 3.85 | 3.09 | 17.02 |
| output_read | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| other | 0.29 | 0.34 | 6.89 | 8.73 | 6.86 | 25.8 | 40.32 |
| wall | 9.25 | 10.15 | 346.96 | 416.91 | 375.79 | 1368.3 | 1914.32 |
| partition_reads | 10 | 10 | 202 | 202 | 202 | 202 | 202 |
| commits | 8 | 8 | 200 | 200 | 200 | 200 | 200 |

At large scale the median kernel stage increased from 736 to 931 ms. Commit and receipt-index medians together increased from 28 to 47 ms. The two histories use different synthetic dates and shared-host conditions, so the wall-time gap cannot be assigned to history length alone.

The store indexes receipts by byte offset and can append a batch under one lock with one log sync. Verification checks the staged Parquet footer, schema and row count. The commit count above counts outputs. It does not count sync calls.

**Group layout and independent baseline.** Median time at one day of history. Each row keeps the alpha count fixed within its profile. The independent mode reads and matches keys separately per group.

| Profile | Layout | Day | Rings | Independent | Day opens | Independent opens |
| --- | --- | --- | --- | --- | --- | --- |
| tiny | 8x3 | 9.25 | 8.95 | 11.22 | 10 | 24 |
| tiny | 24x1 | 21.5 | 23.08 | 31.43 | 26 | 72 |
| dev | 200x5 | 346.96 | 346.42 | 522.15 | 202 | 600 |
| dev | 1000x1 | 1041.18 | 1129.03 | 1988.32 | 1002 | 3000 |
| dev | 50x20 | 138.2 | 141.57 | 183.81 | 52 | 150 |
| dev | 10x100 | 69.16 | 70.69 | 77.85 | 12 | 30 |
| realistic | 200x5 | 1368.3 | 1800.53 | 3013.48 | 202 | 600 |
| realistic | 1000x1 | 8907.78 | 9813.14 | 19332.8 | 1002 | 3000 |
| realistic | 50x20 | 1278.12 | 1406.32 | 1897.64 | 52 | 150 |

**Estimated fixed costs from measured layout medians.** Least-squares slope in ms per group and intercept in ms per day. Each fit uses only the layouts above for its profile. These are descriptive fits.

| Profile | Read mode | Per group | Per day |
| --- | --- | --- | --- |
| tiny | independent | 1.263 | 1.11 |
| tiny | shared_day | 0.766 | 3.12 |
| tiny | shared_rings | 0.883 | 1.88 |
| dev | independent | 1.904 | 93.23 |
| dev | shared_day | 0.953 | 98.56 |
| dev | shared_rings | 1.045 | 92.89 |
| realistic | independent | 19.033 | 151.0 |
| realistic | shared_day | 8.494 | 312.19 |
| realistic | shared_rings | 9.237 | 491.3 |

## Status by gate

The matrix contains 61 mandatory IDs. Worst variant across profiles determines status. The merged evidence includes 316 correctness rows and 1221 timing records, including warmups where recorded.

| Profile | Passed rows | Semantic failures | Numerical passes / reported | Bitwise equal / reported | Unequal bits |
| --- | --- | --- | --- | --- | --- |
| tiny | 153 | 0 | 18/18 | 9/10 | M-06 |
| dev | 83 | 0 | 14/14 | 5/6 | M-06 |
| realistic | 80 | 0 | 13/13 | 4/5 | M-06 |

The seed checks passed 12/12 and the local suite passed 393/393. Tiny ran all eight stages. Dev passed six stages with the matching Tiny Access results. Blank fields carry no bitwise approval. The table above counts populated flags, including TC04 aggregation. The only unequal flags were the three M-06 oracle comparisons. The next table checks the underlying replay files.

| Profile | Barra exact replays | Ridge exact replays | Max abs across Barra solvers | Equal layout pairs / checked |
| --- | --- | --- | --- | --- |
| tiny | 6 | 18 | 3.89e-15 | 0/1 |
| dev | 11 | 12 | 1.83e-14 | 0/3 |
| realistic | 8 | 12 | 1.84e-14 | 1/2 |

Barra B2 and B3 differed in low bits. Regrouping alphas could also change bits. Both comparisons met their numerical budgets.

<details>
<summary>Mandatory checks by ID, including Core, Access and TC04</summary>

| ID | Case | Result | Rows | Profiles |
| --- | --- | --- | --- | --- |
| T-01 | Temporal | PASS | 1 | tiny |
| T-02 | Temporal | PASS | 1 | tiny |
| T-03 | Temporal | PASS | 3 | dev, tiny |
| T-04 | Temporal | PASS | 1 | tiny |
| T-05 | Temporal | PASS | 1 | tiny |
| T-06 | Temporal | PASS | 1 | tiny |
| T-07 | Temporal | PASS | 1 | tiny |
| T-08 | Temporal | PASS | 3 | dev, tiny |
| T-09 | Temporal | PASS | 5 | dev, realistic, tiny |
| T-10 | Temporal | PASS | 5 | dev, realistic, tiny |
| T-11 | Temporal | PASS | 1 | tiny |
| T-12 | Temporal | PASS | 4 | dev, tiny |
| T-13 | Temporal | PASS | 1 | tiny |
| T-14 | Temporal | PASS | 5 | dev, realistic, tiny |
| B01 | Barra | PASS | 12 | dev, realistic, tiny |
| B02 | Barra | PASS | 6 | dev, realistic, tiny |
| B03 | Barra | PASS | 12 | dev, realistic, tiny |
| B04 | Barra | PASS | 6 | dev, realistic, tiny |
| B05 | Barra | PASS | 6 | dev, realistic, tiny |
| B06 | Barra | PASS | 18 | dev, realistic, tiny |
| B07 | Barra | PASS | 9 | dev, realistic, tiny |
| B08 | Barra | PASS | 3 | dev, realistic, tiny |
| B09 | Barra | PASS | 3 | dev, realistic, tiny |
| B10 | Barra | PASS | 12 | dev, realistic, tiny |
| B11 | Barra | PASS | 6 | dev, realistic, tiny |
| B12 | Barra | PASS | 3 | dev, realistic, tiny |
| R01 | Ridge | PASS | 3 | dev, realistic, tiny |
| R02 | Ridge | PASS | 3 | dev, realistic, tiny |
| R03 | Ridge | PASS | 3 | dev, realistic, tiny |
| R04 | Ridge | PASS | 3 | dev, realistic, tiny |
| R05 | Ridge | PASS | 3 | dev, realistic, tiny |
| R06 | Ridge | PASS | 3 | dev, realistic, tiny |
| R07 | Ridge | PASS | 3 | dev, realistic, tiny |
| R08 | Ridge | PASS | 3 | dev, realistic, tiny |
| R09 | Ridge | PASS | 3 | dev, realistic, tiny |
| R10 | Ridge | PASS | 6 | dev, realistic, tiny |
| R11 | Ridge | PASS | 42 | dev, realistic, tiny |
| R12 | Ridge | PASS | 3 | dev, realistic, tiny |
| R13 | Ridge | PASS | 3 | dev, realistic, tiny |
| R14 | Ridge | PASS | 3 | dev, realistic, tiny |
| A01 | Access | PASS | 6 | tiny |
| A02 | Access | PASS | 1 | tiny |
| A03 | Access | PASS | 1 | tiny |
| A04 | Access | PASS | 3 | tiny |
| A05 | Access | PASS | 10 | tiny |
| A06 | Access | PASS | 2 | tiny |
| A07 | Access | PASS | 1 | tiny |
| A08 | Access | PASS | 3 | tiny |
| A09 | Access | PASS | 1 | tiny |
| A10 | Access | PASS | 2 | tiny |
| A11 | Access | PASS | 2 | tiny |
| A12 | Access | PASS | 3 | tiny |
| A13 | Access | PASS | 5 | tiny |
| LT003-S5 | Access | PASS | 6 | tiny |
| M-01 | Multivalue | PASS | 3 | dev, realistic, tiny |
| M-02 | Multivalue | PASS | 36 | dev, realistic, tiny |
| M-03 | Multivalue | PASS | 6 | dev, realistic, tiny |
| M-04 | Multivalue | PASS | 3 | dev, realistic, tiny |
| M-05 | Multivalue | PASS | 3 | dev, realistic, tiny |
| M-06 | Multivalue | PASS | 3 | dev, realistic, tiny |
| M-07 | Multivalue | PASS | 3 | dev, realistic, tiny |

</details>

## Final review fixes

All 23 Critical reproductions passed on the measured revision. The six regression files ran 63 tests, including parameter variants and companion checks. These assertions replay the failing inputs and check the repaired behavior. The original print-only script would stop at the first expected refusal. The test paths are in the reproduction commands.

| # | Area | Verified behavior | Result |
|---|---|---|---|
| 1 | Output safety | Mock generation and Ridge preserve unowned files and reject unsafe targets. | PASS |
| 2 | PIT rows | Delayed labels and weights give 0 then 4 rows, or 4 then 0 in reverse. | PASS |
| 3 | Empty fit | Empty windows block the pin and retry when rows mature. | PASS |
| 4 | Model identity | L=4 and L=2 yield 13 and 7 rows. Reuse across windows conflicts. | PASS |
| 5 | Single-day range | The isolated shard carries the same origin, pin and values as full history. | PASS |
| 6 | Ridge stability | Equal features with an unsafe Gram matrix trigger refusal despite zero residual. | PASS |
| 7 | Operator order | Sorting IDs permutes values and fill marks together. | PASS |
| 8 | Alignment | Reversing source IDs under unchanged lineage rebuilds the gather. | PASS |
| 9 | Reserved keys | Operators cannot overwrite date, instrument or segment keys. | PASS |
| 10 | Forecast time | Impossible timestamps quarantine. Visibility precedes revision choice. | PASS |
| 11 | Residual risk | A lost masked direction triggers quarantine. Both ranks remain visible. | PASS |
| 12 | Negative weight | Barra and Ridge reject visible negatives even without exposure or label. | PASS |
| 13 | Fixture identity | Changed Barra and forecast specifications allocate distinct snapshots. | PASS |
| 14 | Export identity | Mixed stores export one selected snapshot with unique keys. | PASS |
| 15 | Latency failure | An injected exception fails M-07 even with an old summary. | PASS |
| 16 | Numerical gate | Injected error 99 fails the chain and sweep despite semantic agreement. | PASS |
| 17 | CLI status | Failed comparisons exit 1. Unsafe targets exit 2. | PASS |
| 18 | Stale evidence | Failed A12, mismatched revisions and empty runs cannot inherit a pass. | PASS |
| 19 | YAML routing | Custom Ridge YAML and rebased Access output paths reach the runners. | PASS |
| 20 | B0 baseline | Raw WLS builds zero optimized bases and pays zero basis time. | PASS |
| 21 | Memory | Driver, child, worker and simultaneous aggregate RSS remain distinct. | PASS |
| 22 | Fractional cutoff | Exact cutoff included, +1 ns and +1 ms excluded, invalid groups isolated. | PASS |
| 23 | Release rules | Matrix-derived counts, ownership and separate tolerance and strict gates agree. | PASS |

## Measured benchmark tables

### Barra residualization

B0 solves raw weighted least squares. B1 operates per column, B2 groups exact masks, B3 validates direct or complement projections, and B4 distributes B3 by date. The weighted and raw error budgets are both 1e−8. The table counts column routes across configured scenarios and paths. Fallback and quarantine days are group counts.

| Profile | Published | Direct | Complement | SVD | High precision | Exact zero | Empty | Quarantine | Max weighted | Max raw | Rank mismatches | Group days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny | 1698 | 892 | 374 | 288 | 0 | 144 | 66 | 0 | 2.54e-15 | 3.67e-15 | 0 | fallback 9, fresh 294, quarantined 9 |
| dev | 158496 | 97984 | 37472 | 11520 | 0 | 11520 | 1632 | 0 | 4.18e-15 | 4.23e-15 | 0 | fallback 9, fresh 2502, quarantined 189 |
| realistic | 238400 | 0 | 238400 | 0 | 0 | 0 | 400 | 0 | 3.68e-15 | 3.78e-15 | 0 | fallback 3, fresh 597 |

Stage totals can overlap across Dask workers. RSS is process high-water memory for sequential runs and sampled aggregate memory for B4, in MiB.

**Barra tiny**

| Path | Workers | Days/block | Runs | P50 | P95 | Scan P50 | Solve P50 | Verify P50 | Write P50 | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 1 | 8 | 5 | 11.063 | 11.501 | 0.496 | 0.938 | 0.0 | 1.032 | 130.8 |
| B1 | 1 | 8 | 5 | 11.996 | 13.798 | 0.477 | 0.395 | 0.45 | 1.007 | 131.0 |
| B2 | 1 | 8 | 5 | 11.353 | 13.143 | 0.47 | 0.221 | 0.236 | 1.036 | 131.2 |
| B3 | 1 | 8 | 5 | 10.752 | 11.077 | 0.46 | 0.016 | 0.67 | 1.01 | 131.2 |
| B4 | 1 | 1 | 5 | 39.362 | 44.088 | 5.08 | 0.017 | 0.779 | 2.527 | 287.9 |
| B4 | 1 | 4 | 5 | 27.496 | 28.027 | 0.539 | 0.017 | 0.727 | 1.286 | 297.2 |
| B4 | 4 | 1 | 5 | 22.192 | 22.901 | 8.36 | 0.023 | 1.098 | 6.229 | 684.8 |
| B4 | 4 | 4 | 5 | 21.225 | 21.626 | 0.63 | 0.018 | 0.748 | 1.617 | 717.8 |

**Barra dev**

| Path | Workers | Days/block | Runs | P50 | P95 | Scan P50 | Solve P50 | Verify P50 | Write P50 | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B0 | 1 | 60 | 5 | 1357.739 | 1536.388 | 11.095 | 1082.062 | 0.0 | 7.232 | 2147.2 |
| B1 | 1 | 60 | 5 | 736.308 | 865.459 | 10.394 | 52.51 | 85.359 | 7.192 | 2147.2 |
| B2 | 1 | 60 | 5 | 361.969 | 381.166 | 9.858 | 13.769 | 18.16 | 7.309 | 2147.2 |
| B3 | 1 | 60 | 5 | 391.386 | 435.975 | 10.083 | 4.423 | 74.766 | 7.437 | 2147.2 |
| B4 | 1 | 1 | 5 | 639.571 | 774.035 | 136.786 | 4.471 | 78.957 | 20.913 | 1996.9 |
| B4 | 1 | 20 | 5 | 452.59 | 558.881 | 15.329 | 4.611 | 78.463 | 7.876 | 2383.3 |
| B4 | 1 | 60 | 5 | 437.492 | 532.722 | 10.364 | 4.531 | 77.716 | 7.397 | 2636.9 |
| B4 | 4 | 1 | 5 | 238.051 | 266.124 | 186.173 | 5.683 | 103.906 | 41.711 | 2556.8 |
| B4 | 4 | 20 | 5 | 212.64 | 271.808 | 21.055 | 5.566 | 105.025 | 13.002 | 3175.2 |
| B4 | 4 | 60 | 5 | 451.071 | 865.598 | 10.927 | 4.573 | 77.916 | 7.429 | 2035.0 |
| B4 | 8 | 1 | 5 | 347.587 | 398.106 | 897.955 | 11.624 | 221.269 | 106.133 | 1784.0 |
| B4 | 8 | 20 | 5 | 282.557 | 378.558 | 30.012 | 8.407 | 149.966 | 17.374 | 2663.5 |
| B4 | 8 | 60 | 5 | 1352.868 | 1606.759 | 31.296 | 9.386 | 186.665 | 20.931 | 2719.7 |

**Barra realistic**

| Path | Workers | Days/block | Runs | P50 | P95 | Scan P50 | Solve P50 | Verify P50 | Write P50 | RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B2 | 1 | 300 | 3 | 48922.256 | 61684.602 | 412.05 | 3255.614 | 3023.331 | 163.638 | 16369.0 |
| B3 | 1 | 300 | 3 | 63026.459 | 74342.65 | 410.445 | 1597.147 | 24803.808 | 127.296 | 16369.0 |
| B4 | 1 | 20 | 3 | 65819.24 | 66015.36 | 466.223 | 1663.342 | 27897.509 | 320.211 | 16623.0 |
| B4 | 1 | 60 | 3 | 64605.003 | 64920.417 | 338.05 | 1609.612 | 26829.025 | 216.189 | 17130.0 |
| B4 | 4 | 20 | 3 | 26280.679 | 26962.793 | 614.753 | 2424.591 | 43019.232 | 279.528 | 23653.3 |
| B4 | 4 | 60 | 3 | 30386.76 | 39814.453 | 434.502 | 1985.784 | 34503.564 | 135.814 | 23761.9 |
| B4 | 8 | 20 | 3 | 19912.898 | 23595.695 | 700.31 | 4117.908 | 80185.965 | 242.997 | 32223.4 |
| B4 | 8 | 60 | 3 | 18866.989 | 28902.344 | 395.393 | 2223.674 | 40866.308 | 141.731 | 30210.9 |

### Rolling and expanding Ridge

Daily contributions share one valid-row mask. The sum-loss solve adds λ once and omits the intercept. R0 and R1 are refit baselines. R2 and R4 cover the pipeline. R3 reads cached daily contributions. A dash indicates that one observation cannot establish a tail percentile.

| Profile | Path | Workers | Runs | P50 or single | P95 |
| --- | --- | --- | --- | --- | --- |
| tiny | R0_raw_reference_refit | 1 | 5 | 25.27 | 25.52 |
| tiny | R1_stream_window_gram | 1 | 5 | 25.13 | 27.14 |
| tiny | R2_cold_pipeline | 1 | 5 | 81.34 | 84.05 |
| tiny | R3_warm_refit | 1 | 5 | 7.57 | 7.64 |
| tiny | R4_dask_sharded | 1 | 5 | 87.13 | 89.89 |
| tiny | R4_dask_sharded | 4 | 5 | 83.79 | 88.44 |
| tiny | R4_dask_sharded | 8 | 5 | 92.96 | 96.22 |
| dev | R0_raw_reference_refit | 1 | 5 | 2267.73 | 9866.5 |
| dev | R1_stream_window_gram | 1 | 5 | 2410.8 | 9207.35 |
| dev | R2_cold_pipeline | 1 | 5 | 2945.31 | 6000.6 |
| dev | R3_warm_refit | 1 | 5 | 503.03 | 2040.88 |
| dev | R4_dask_sharded | 1 | 5 | 3330.21 | 6842.13 |
| dev | R4_dask_sharded | 4 | 5 | 2983.41 | 6082.26 |
| dev | R4_dask_sharded | 8 | 5 | 3716.35 | 7063.95 |
| realistic | R2_cold_pipeline | 1 | 1 | 144570.31 | — |
| realistic | R3_warm_refit | 1 | 1 | 54530.96 | — |
| realistic | R4_dask_sharded | 8 | 1 | 128613.86 | — |

| Profile | J checks | Fit checks | Max abs J | Max abs β | Max abs prediction | Max solve residual | Daily stats | Warm raw reads | Infer label/weight reads |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny | 23 | 15 | 3.55e-15 | 5.55e-16 | 8.88e-16 | 2.34e-16 | 13 | 0 | 0 |
| dev | 1417 | 16 | 5.68e-14 | 1.03e-15 | 6.44e-15 | 2.65e-16 | 710 | 0 | 0 |
| realistic | 120 | 12 | 1.96e-11 | 1.50e-15 | 9.99e-15 | 3.35e-16 | 2470 | 0 | 0 |

**Warm refit targets.** Median per-run averages in ms per fit. Targets are <500 ms for merge and <50 ms for solve. Total includes cache reads.

| Profile | Fits/run | Merge | Solve | Total |
| --- | --- | --- | --- | --- |
| tiny | 7 | 0.0057 | 0.0517 | 1.0813 |
| dev | 8 | 0.1641 | 0.1289 | 62.8789 |
| realistic | 62 | 2.0286 | 0.9124 | 879.5316 |

The measured averages were below both component targets in all profiles. The fault scenario excluded three degraded sample days from training. The large run built 2,470 daily statistics. Warm refitting still took 54.53 seconds over 62 fits including reads. Inference read neither training data nor Gram matrices.

### Ridge K sweep

Each K uses 760 sessions and 3,000 instruments. Every run starts a fresh interpreter. One synchronous warmup per K precedes two timed passes through all 13 cells. Each K has its own first timed reference. All 81 large runs reported one Polars thread and single-threaded OpenBLAS pools. The 75 timed runs beyond the three references matched their reference on semantics, masks, tolerance and bits. Phase columns are median wall times. Fits run in date order.

The two synchronous observations spanned 36.13–72.51 s at K=50, 55.95–92.93 s at K=100 and 96.05–145.76 s at K=200. The synchronous baseline uses one 760-day block. Dask changes the block size as well as scheduling.

**Realistic · large sweep**

| K | Scheduler | Workers | Days/block | P50 | P95 | L1 | Plan | Prepare | Fit | Infer | Bitwise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 50 | sync | 1 | 760 | 54320.9 | 70693.5 | 31571.6 | 1050.8 | 11741.8 | 816.8 | 9080.0 | True |
| 50 | threads | 1 | 20 | 34470.2 | 39858.1 | 13566.2 | 434.9 | 11250.2 | 515.2 | 8623.0 | True |
| 50 | threads | 1 | 60 | 37647.9 | 45663.7 | 14104.8 | 576.5 | 12222.5 | 911.8 | 9754.2 | True |
| 50 | threads | 4 | 20 | 28284.6 | 33830.1 | 10850.0 | 663.6 | 7924.4 | 525.5 | 8243.7 | True |
| 50 | threads | 4 | 60 | 27956.8 | 35142.1 | 13365.0 | 762.2 | 7374.4 | 645.0 | 5729.9 | True |
| 50 | threads | 8 | 20 | 33701.8 | 40391.4 | 13010.2 | 490.1 | 8633.5 | 634.5 | 10860.2 | True |
| 50 | threads | 8 | 60 | 30413.2 | 39282.2 | 13322.8 | 808.9 | 7780.0 | 556.6 | 7848.5 | True |
| 50 | processes | 1 | 20 | 40921.2 | 50259.6 | 14629.1 | 810.3 | 13596.3 | 890.9 | 10939.8 | True |
| 50 | processes | 1 | 60 | 42727.6 | 51429.8 | 15863.3 | 808.2 | 13453.6 | 883.4 | 11659.8 | True |
| 50 | processes | 4 | 20 | 46816.8 | 56971.9 | 15844.6 | 961.9 | 13063.2 | 869.6 | 16021.8 | True |
| 50 | processes | 4 | 60 | 58799.3 | 64676.6 | 19786.6 | 1312.0 | 16426.8 | 1148.4 | 20061.1 | True |
| 50 | processes | 8 | 20 | 42422.9 | 45896.8 | 16653.5 | 1195.4 | 11325.2 | 1154.3 | 12027.3 | True |
| 50 | processes | 8 | 60 | 40953.1 | 41806.8 | 15771.1 | 1120.8 | 11191.1 | 1064.7 | 11734.8 | True |
| 100 | sync | 1 | 760 | 74441.3 | 91079.8 | 43670.9 | 1503.3 | 16581.4 | 1317.7 | 11316.2 | True |
| 100 | threads | 1 | 20 | 56201.1 | 69233.4 | 21659.1 | 403.8 | 18645.5 | 702.4 | 14718.9 | True |
| 100 | threads | 1 | 60 | 55841.9 | 70341.7 | 23496.7 | 545.5 | 18065.8 | 887.5 | 12760.8 | True |
| 100 | threads | 4 | 20 | 43831.8 | 57001.4 | 18119.4 | 435.8 | 13203.7 | 662.9 | 11329.2 | True |
| 100 | threads | 4 | 60 | 39187.6 | 48073.6 | 17324.3 | 456.1 | 11657.7 | 690.5 | 8973.1 | True |
| 100 | threads | 8 | 20 | 51825.8 | 61753.3 | 23063.4 | 523.6 | 13298.8 | 1228.8 | 13629.0 | True |
| 100 | threads | 8 | 60 | 49149.3 | 61717.0 | 22414.6 | 538.4 | 12585.0 | 1115.8 | 12402.4 | True |
| 100 | processes | 1 | 20 | 85533.8 | 102204.3 | 34998.1 | 1980.1 | 25025.7 | 1644.6 | 21818.4 | True |
| 100 | processes | 1 | 60 | 73689.1 | 83080.7 | 29564.1 | 1184.6 | 22205.2 | 1606.4 | 19075.8 | True |
| 100 | processes | 4 | 20 | 80947.3 | 89566.8 | 29269.5 | 1146.0 | 24305.5 | 1570.7 | 24590.2 | True |
| 100 | processes | 4 | 60 | 77571.9 | 83982.9 | 30119.3 | 1081.4 | 23279.8 | 1686.4 | 21348.8 | True |
| 100 | processes | 8 | 20 | 66525.9 | 70712.8 | 23122.7 | 1717.1 | 18410.2 | 1700.5 | 21499.9 | True |
| 100 | processes | 8 | 60 | 61201.2 | 68194.0 | 24314.7 | 1581.8 | 16384.5 | 1755.6 | 17102.4 | True |
| 200 | sync | 1 | 760 | 120906.2 | 143277.1 | 66417.8 | 1946.4 | 29625.5 | 3314.4 | 19548.9 | True |
| 200 | threads | 1 | 20 | 77456.8 | 84790.4 | 34118.9 | 440.8 | 27116.5 | 973.6 | 14736.1 | True |
| 200 | threads | 1 | 60 | 77802.9 | 79576.3 | 33553.8 | 497.1 | 27534.4 | 956.8 | 15197.9 | True |
| 200 | threads | 4 | 20 | 61534.8 | 64374.4 | 28521.9 | 469.8 | 17899.8 | 907.2 | 13673.3 | True |
| 200 | threads | 4 | 60 | 62097.0 | 63619.0 | 29336.1 | 613.8 | 17543.2 | 1181.2 | 13353.6 | True |
| 200 | threads | 8 | 20 | 76218.7 | 83388.2 | 36216.4 | 563.4 | 21352.6 | 1103.8 | 16909.1 | True |
| 200 | threads | 8 | 60 | 66436.5 | 72365.9 | 31788.5 | 466.1 | 19384.1 | 882.0 | 13851.6 | True |
| 200 | processes | 1 | 20 | 122243.7 | 155869.1 | 42093.6 | 1572.8 | 39309.7 | 3354.3 | 35866.4 | True |
| 200 | processes | 1 | 60 | 131291.0 | 163899.7 | 39117.4 | 1245.9 | 44876.6 | 3370.1 | 42627.6 | True |
| 200 | processes | 4 | 20 | 135414.5 | 174855.0 | 45882.9 | 1487.2 | 44887.8 | 3413.9 | 39691.1 | True |
| 200 | processes | 4 | 60 | 150907.1 | 213028.1 | 42780.2 | 1297.6 | 49709.7 | 3659.4 | 53408.0 | True |
| 200 | processes | 8 | 20 | 102988.9 | 141514.0 | 33642.3 | 1209.2 | 33404.1 | 3268.8 | 31416.6 | True |
| 200 | processes | 8 | 60 | 103141.8 | 139896.3 | 33372.6 | 1249.0 | 31877.9 | 3414.6 | 33171.7 | True |

| K | Single P50 | First faster Dask cell by worker count | Fastest cell | Faster cells |
| --- | --- | --- | --- | --- |
| 100 | 74441.3 | threads w1 s60 P50 55841.9 ms | threads w4 s60 P50 39187.6 ms | 9 |
| 200 | 120906.2 | threads w1 s20 P50 77456.8 ms | threads w4 s20 P50 61534.8 ms | 8 |
| 50 | 54320.9 | threads w1 s20 P50 34470.2 ms | threads w4 s60 P50 27956.8 ms | 11 |

**Tiny · small-clock smoke**

| K | Scheduler | Workers | Days/block | P50 | P95 | L1 | Plan | Prepare | Fit | Infer | Bitwise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 3 | sync | 1 | 16 | 160.3 | 162.5 | 72.8 | 4.9 | 18.1 | 20.4 | 23.4 | True |
| 3 | threads | 1 | 4 | 155.1 | 155.4 | 74.0 | 2.8 | 16.6 | 19.4 | 23.5 | True |
| 3 | threads | 4 | 4 | 154.6 | 155.2 | 74.3 | 2.7 | 16.1 | 19.6 | 22.9 | True |
| 3 | processes | 1 | 4 | 814.2 | 820.5 | 288.0 | 4.8 | 230.9 | 24.1 | 247.7 | True |
| 3 | processes | 4 | 4 | 848.5 | 851.6 | 302.9 | 5.7 | 242.2 | 25.5 | 253.0 | True |
| 4 | sync | 1 | 16 | 159.8 | 160.2 | 72.5 | 5.2 | 18.4 | 21.8 | 23.1 | True |
| 4 | threads | 1 | 4 | 157.3 | 158.6 | 75.2 | 2.7 | 16.5 | 20.2 | 23.9 | True |
| 4 | threads | 4 | 4 | 159.8 | 162.4 | 76.0 | 2.9 | 17.0 | 21.3 | 23.2 | True |
| 4 | processes | 1 | 4 | 845.8 | 877.1 | 299.8 | 5.2 | 244.1 | 24.3 | 251.8 | True |
| 4 | processes | 4 | 4 | 838.9 | 850.3 | 297.7 | 5.2 | 240.4 | 25.4 | 250.9 | True |

| K | Single P50 | First faster Dask cell by worker count | Fastest cell | Faster cells |
| --- | --- | --- | --- | --- |
| 3 | 160.3 | threads w1 s4 P50 155.1 ms | threads w4 s4 P50 154.6 ms | 2 |
| 4 | 159.8 | threads w1 s4 P50 157.3 ms | threads w1 s4 P50 157.3 ms | 1 |

### Engine backfill

| Profile | Group-days | Mode | Workers | Days/block | Runs | P50 | P95 | Non-fresh |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny | 48 | single_process | 1 | 6 | 2 | 45.43 | 45.52 | 0 |
| tiny | 48 | dask | 1 | 1 | 2 | 69.08 | 69.50 | 0 |
| tiny | 48 | dask | 1 | 3 | 2 | 67.48 | 78.12 | 0 |
| tiny | 48 | dask | 4 | 1 | 2 | 42.50 | 46.68 | 0 |
| tiny | 48 | dask | 4 | 3 | 2 | 36.92 | 37.24 | 0 |
| dev | 4000 | single_process | 1 | 20 | 3 | 5707.21 | 5797.16 | 0 |
| dev | 4000 | dask | 1 | 1 | 3 | 6757.41 | 6789.89 | 0 |
| dev | 4000 | dask | 1 | 5 | 3 | 6053.48 | 6104.68 | 0 |
| dev | 4000 | dask | 1 | 20 | 3 | 5766.90 | 5797.95 | 0 |
| dev | 4000 | dask | 4 | 1 | 3 | 2665.28 | 2767.81 | 0 |
| dev | 4000 | dask | 4 | 5 | 3 | 2593.09 | 2688.92 | 0 |
| dev | 4000 | dask | 4 | 20 | 3 | 5783.48 | 5821.78 | 0 |
| dev | 4000 | dask | 8 | 1 | 3 | 1989.19 | 2210.22 | 0 |
| dev | 4000 | dask | 8 | 5 | 3 | 2692.65 | 2740.39 | 0 |
| dev | 4000 | dask | 8 | 20 | 3 | 5932.21 | 6193.19 | 0 |
| realistic | 4000 | single_process | 1 | 20 | 2 | 60367.32 | 64100.21 | 0 |
| realistic | 4000 | dask | 1 | 5 | 2 | 63440.98 | 71873.90 | 0 |
| realistic | 4000 | dask | 1 | 20 | 2 | 62194.53 | 64246.77 | 0 |
| realistic | 4000 | dask | 4 | 5 | 2 | 17134.41 | 20002.75 | 0 |
| realistic | 4000 | dask | 4 | 20 | 2 | 57292.02 | 59159.43 | 0 |
| realistic | 4000 | dask | 8 | 5 | 2 | 15524.61 | 15961.73 | 0 |
| realistic | 4000 | dask | 8 | 20 | 2 | 61491.87 | 67500.19 | 0 |

## PIT, fallback and replay

**Core T-01 through T-14.** All 9 replay comparisons matched keys, provenance, masks and bits. The raw clock applies one trading-day offset plus each declared shift. Manifest commitment and cutoff visibility are checked separately. Whole groups carry the previous legal origin. Training excludes degraded observations. Derived inputs stay on use day.

### S4 combined chain

| Profile | Scenario | Groups | Receipts | Statuses | Replay bits |
| --- | --- | --- | --- | --- | --- |
| tiny | base | 7 | 112 | fresh 94, unavailable 18 | PASS |
| tiny | faults | 7 | 112 | fallback 12, fresh 77, unavailable 23 | PASS |
| dev | base | 9 | 6840 | fresh 5276, unavailable 1564 | PASS |
| dev | faults | 9 | 6840 | fallback 15, fresh 5261, unavailable 1564 | PASS |

Full, incremental and date-sharded base runs agreed. Fault replays preserved fallback origins. Adding Barra left Ridge receipts unchanged. The missing partition and late-cutoff cases are distinct from a committed empty cross-section.

### Access and alignment

A12 compared 56 Barra and Ridge stores against `657c89b`. Keys, masks, bindings and bits matched with maximum absolute difference 0.0. A13 used a local smoke grid and a separate 2,400-second Linux budget. Unrun routes retain their stop reasons.

**Smoke grid** · 4/4 cells measured. All 24 measured routes agreed. 0 routes were outside budget. No failures or timeouts.

**Scale grid** · 15/360 cells measured. All 86 measured routes agreed. 2,074 routes were outside budget. No failures or timeouts.

Matched cell `a100_f20_c0100_correlated_w5` over ten output days. The workload uses 100 alphas, 20 families, 10% correlated coverage and a five-day window.

| Route | P50 ms | P95 ms | Opens | Maps | RSS MiB |
| --- | --- | --- | --- | --- | --- |
| independent | 16006.0 | 16025.6 | 25000 | 25000 | 146.5 |
| shared_scan | 2876.6 | 2939.7 | 1000 | 25000 | 141.6 |
| shared_map | 1907.6 | 2025.0 | 1000 | 1000 | 141.7 |
| shared_block | 1524.6 | 1559.6 | 1000 | 1000 | 142.9 |
| shared_ring | 1035.5 | 1042.1 | 280 | 280 | 149.1 |
| dask_time_slices | 1773.0 | 1903.6 | 520 | 520 | 141.2 |

### TC04 multivalue forecasts

Raw analyst records retain revision and expiry information. M-01 through M-07 cover active sets, future records, missing and empty inputs, replay and aggregation. The M-06 comparison uses the independent raw oracle. Small aggregation differences remain within tolerance.

| Profile | Execution | Runs | P50 | P95 | Max | Active rows | M-06 max abs | Oracle bits |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tiny | fresh_process | 25 | 189.527 | 201.1 | 202.471 | 64 | 1.42e-14 | different |
| tiny | single | 25 | 9.522 | 10.916 | 12.278 | 64 | 1.42e-14 | different |
| dev | fresh_process | 25 | 222.564 | 227.033 | 229.069 | 3156 | 2.13e-14 | different |
| dev | single | 25 | 31.861 | 37.851 | 157.089 | 3156 | 2.13e-14 | different |
| realistic | fresh_process | 25 | 902.985 | 923.734 | 1285.165 | 117082 | 3.55e-14 | different |
| realistic | single | 25 | 550.833 | 565.976 | 696.755 | 117082 | 3.55e-14 | different |

The 5,000-instrument case used 300 sessions. Its raw oracle checked 1,170,000 instrument-days across 234 fresh sessions after 66 unavailable sessions. Each of six replay modes matched all 1,200 full-run receipts, including the fault cases. The checks covered 1,404 identical segmented blocks.

## Execution notes

Initial remote launches used an interpreter missing mpmath. The grid on that interpreter was stopped. The reported cases all ran in the isolated environment. An empty temporary full-scale YAML was rejected and regenerated before measurement. The Barra tests logged two automatic Dask dashboard port changes. No failed launch contributed a timing.

## Unmet production gates

Strict production bitwise approval is **NOT_APPROVED**. Fixed-backend replay does not certify portability across machines, thread counts or layouts. Maximum fallback depth remains unset. Barra uses research-grade numerical certificates. Ridge inference tolerance remains provisional. See [decisions](DECISIONS.md).

## Reproduce

Run on a clean checkout of the measured revision with the dependencies in `requirements-dev.txt`. Use the same thread limits on both hosts. The local commands run in sequence because they share evidence directories.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export POLARS_MAX_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m unittest discover -s checks -v
python -m pytest -q tests/test_ltqe4_review_fixes.py tests/test_runtime_review.py tests/{access,barra,multivalue,ridge}/test_review_regressions.py
python -m quant_engine acceptance -c configs/acceptance/tiny.yaml
python -m quant_engine acceptance -c configs/acceptance/dev.yaml
python -m pytest -q
```

The Linux run executed the components of `configs/acceptance/realistic.yaml` concurrently with one sweep process per K and separate output roots. These commands reproduce the same workloads sequentially. The additional B3 pass uses a copy of the Barra YAML with `profile: full_scale`, the days override removed and separate work, output, store and dump paths.

```bash
python -m quant_engine.acceptance --case barra --profile realistic
python -m quant_engine.acceptance --case ridge --profile realistic
python -m quant_engine benchmark -c configs/benchmark/realistic.yaml
python -m quant_engine sweep -c configs/sweep/realistic.yaml
python -c 'from quant_engine.multivalue.acceptance import main; raise SystemExit(main("configs/multivalue/realistic.yaml"))'
python -m quant_engine access grid -c configs/access/grid.yaml
sed 's/realistic/full_scale/g; /^days: 300/d' configs/barra/realistic.yaml > data/full_scale.yaml
python -m quant_engine barra residualize -c data/full_scale.yaml
```

This report combines the two machines' results. A single acceptance invocation rewrites the working report from evidence available locally. Keep the per-profile folders when combining runs. Raw timings, correctness rows, manifests, Access grids and probe evidence stay local.
