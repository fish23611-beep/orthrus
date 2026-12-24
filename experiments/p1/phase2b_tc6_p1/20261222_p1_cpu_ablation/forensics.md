# TC6 四折校准塌缩、CADETS_E3 边界拉动与弱集（CLEARSCOPE_E3 / CADETS_E5）误报与漏检诊断（forensics.md）

> **生成时间**：`2026-12-22 19:05:13`｜**覆盖格数**：`30/30`｜**协议**：TC6 规范 UUID / 每种子 474 GT / 严格预测冻结后关联 GT

## 1. 校准源码核实：折切分、OOF 去重、预算单位、`thr/tau` 依赖与全 VAL 统计量清单

直接核实只读源码 `20261222_p1_vs_9g/scripts/eval_stream_cell.py` 及 `paper2/backend.py`、`paper2/backend_v2.py`：

1. **折切分机制**：
   - `H-no-floor` 与 `H`：调用 `tf.split_val_balanced_diurnal_blocks(..., buffer_ns=900s)`，将 VAL 切为最多 `2K=12` 个事件均衡且带 15 min 静默隔离槽的昼夜交替块，偶块为 Fold 0、奇块为 Fold 1，做 2 折 OOF（`f0→f1`、`f1→f0`）。
   - `S4_robust` 与本实验全部 4 折消融（`S4_std_*` / `S4_rob_*`）：调用 `_split_val_k_time_blocks(bundle, k_blocks=4, buffer_ns=900s)`，按 VAL 时间总跨度 `[t_min, t_max]` 均分 4 个连续时间块 `[t0, t1)`，拟合集排除 `[t0-15m, t1+15m)` 缓冲带；各块有效评估时长 `T_b = max(0.25h, (t_last.max - t_first.min)/3.6e12)`。
2. **OOF 同节点去重**：
   - 混池 `pooled` 分配长度为 `len(val_uniq)` 的零数组 `pool`，对每个留出折/块 `b` 的活跃节点 `u_ev` 以闭窗流式回放求得 `max_co_by_nid` 与 `max_si_by_nid`，通过 `np.maximum.at(pool, pos_ev, np.maximum(co_ev, si_ev))` **按节点取跨折最大值去重**。
3. **预算单位与 `thr` / `tau` 依赖**：
   - **节点协作阈值 `thr`**：原混池取第 6 大降序顺序统计量 `np.partition(pool, -6)[-6]`（1-based 降序秩 $k_{\text{total}}=6$，在严格不等式 `co > thr` 下对应全 VAL 最多 **5 个 FP 预算名额**）。
   - **单边 Tier-2 阈值 `tau`**：源码中 `tau = max_{b, u} si_ev(u)`（即 1-based 秩 $k=1$ 的最大值，0 超阈），**不依赖 `thr`**（因此 `tau` 可高于或低于 `thr`，且在 D0/D1 下相同）。
   - **`median_all` / `median_dropFB` 连续比例秩**：对每个留出块 `b` 的独立 OOF 得分 `comb_b = max(co_b, si_b)`，按有效时长占比计算 1-based 连续比例秩 $r_b = 6 \cdot T_b / \sum_j T_j$（4 块等长时 $r_b \approx 1.5$），在降序顺序统计量 $x_{(\lfloor r_b \rfloor)}$ 与 $x_{(\lceil r_b \rceil)}$ 间做线性插值求 $\text{thr}_b$，块内 $\tau_b = \max(\text{si}_b)$；最终对纳入块取中位数（偶数块取中间两值均值）。`median_dropFB` 保持同一套 `thr_b / tau_b`，仅剔除拟合器明确置 `used_fallback_=True` (`fb=1`) 的退化块。
   - **标准 POT (`std`) vs 稳健 POT (`rob`) 关键源码差异**：
     * `QuantilePOTCalibrator` (`std`) 使用 `-log10` 标度，并在 `tail < min_tail` 时向左跨过平局值（`searchsorted(..., side='left') - 1`）；其**没有** `used_fallback_` 属性（`fb` 恒为 `0`，即使在 `CLEARSCOPE_E5 b0` 触发 `sigma=eps=1e-3`）。
     * `RobustQuantilePOTCalibrator` (`rob`) 使用 `-ln` 标度（约为 `std` 的 `ln(10) ≈ 2.3026` 倍）、95% Winsorized 尾部均值与 `iqr_floor = max(1e-3, 0.05*std)`，在 `rob_scale < iqr_floor` 或 `tail < 5` 时明确置 `used_fallback_=True` (`fb=1`)，且未向左跨过平局值（导致 `CLEARSCOPE_E5` 完整 VAL 上 `n_tail=28 < 50`）。
4. **区分 `lower=None` 与全统计量折隔离（仍使用全 VAL 的统计量清单）**：
   - **`lower=None` 已折隔离项**：每个 OOF 折/块内的 POT 拟合（`u_anchor`、`sigma_tail_`、`tw`、`strong`、`pair`）完全仅用拟合折事件，无全 VAL `sigma_tail_` 下界泄露（`H` 则显式传入 `lower=cal_full_std.sigma_tail_`）。
   - **仍使用全 VAL 的统计量**（`H-no-floor` 与 `S4_*` 均继承原实现）：
     1. `hub_deg_passive_val`、`hub_deg_subject_val`：在全 VAL 唯一邻居度上拟合 99.5% 分位 Hub 阈值并传入各折图构建；
     2. 切块时间边界 `[t_min, t_max]`（4 块）及 15-min 静默隔离槽 DP（2 折）；
     3. 混池向量长度 `val_uniq`（仅补零，不影响 top-6）；
     4. 仅用于 TEST 部署（不进入 VAL OOF 空分布）：全 VAL 部署 POT 校准器（`cal_full_std` / `cal_full_rob`）、全 VAL View C 融合器 `vc_fus_sd`、以及 `TRAIN ∪ VAL` 类别可见表 `tv_cat_seen`。
   - **严格仅用 TRAIN 的统计量**：`node_gamma`、`node_train_tpl_count`、`tpl_w2v`、`vb_knn`、`vc_zstd`、`vc_sknn` 及本实验新增 `G3_ratio`。

## 2. 四折 OOF 折来源、尾部塌缩与全 OOF 预算核算

### 2.1 各数据集 S0 逐块诊断（`n_fit / n_tail / raw_sigma / fb / thr_b / tau_b` 与混池 top-6 折来源）

| 数据集 (S0) | 估计器 | 块 | `n_fit` | `n_tail` | `raw_sigma` | `fb` (`eps`底) | `thr_b` | `tau_b` | 混池 `thr` / `tau` | 混池 top-6 折来源 (`b0/b1/b2/b3`) | `median_all` `thr`/`tau` (全OOF超阈/非FB超阈) |
|---|---|---:|---:|---:|---:|---|---:|---:|---|---|---|
| `THEIA_E3` | `std` | `b0` | `133,058` | `134` | `0.46927` | `0` (`eps=0`) | `6.1554` | `6.1554` | `5.237` / `6.155` | `6/0/0/0` (tau:b0) | `4.488`/`4.144` (`13`/`13`) |
| `THEIA_E3` | `std` | `b1` | `155,717` | `153` | `0.54625` | `0` (`eps=0`) | `4.3808` | `4.1824` | 〃 | 〃 | 〃 |
| `THEIA_E3` | `std` | `b2` | `154,078` | `155` | `0.54973` | `0` (`eps=0`) | `4.0218` | `3.7257` | 〃 | 〃 | 〃 |
| `THEIA_E3` | `std` | `b3` | `148,941` | `145` | `0.55426` | `0` (`eps=0`) | `4.5962` | `4.1063` | 〃 | 〃 | 〃 |
| `THEIA_E3` | `rob` | `b0` | `133,058` | `134` | `0.54399` | `0` (`eps=0`) | `13.1769` | `13.1769` | `11.566` / `13.177` | `6/0/0/0` (tau:b0) | `10.240`/`9.438` (`13`/`13`) |
| `THEIA_E3` | `rob` | `b1` | `155,717` | `153` | `0.57732` | `0` (`eps=0`) | `9.9564` | `9.4876` | 〃 | 〃 | 〃 |
| `THEIA_E3` | `rob` | `b2` | `154,078` | `155` | `0.57991` | `0` (`eps=0`) | `9.1760` | `8.4944` | 〃 | 〃 | 〃 |
| `THEIA_E3` | `rob` | `b3` | `148,941` | `145` | `0.57009` | `0` (`eps=0`) | `10.5230` | `9.3884` | 〃 | 〃 | 〃 |
| `CADETS_E3` | `std` | `b0` | `367,644` | `362` | `0.73294` | `0` (`eps=0`) | `2.7720` | `2.7730` | `4.822` / `4.941` | `0/0/6/0` (tau:b2) | `4.265`/`4.265` (`89`/`89`) |
| `CADETS_E3` | `std` | `b1` | `334,536` | `333` | `0.71552` | `0` (`eps=0`) | `4.6783` | `4.6783` | 〃 | 〃 | 〃 |
| `CADETS_E3` | `std` | `b2` | `320,280` | `293` | `0.71665` | `0` (`eps=0`) | `4.9410` | `4.9410` | 〃 | 〃 | 〃 |
| `CADETS_E3` | `std` | `b3` | `256,083` | `257` | `0.54826` | `0` (`eps=0`) | `3.8522` | `3.8522` | 〃 | 〃 | 〃 |
| `CADETS_E3` | `rob` | `b0` | `367,644` | `362` | `0.83158` | `0` (`eps=0`) | `6.3835` | `6.3860` | `11.339` / `11.629` | `0/0/6/0` (tau:b2) | `9.658`/`9.658` (`124`/`124`) |
| `CADETS_E3` | `rob` | `b1` | `334,536` | `333` | `0.78930` | `0` (`eps=0`) | `10.4126` | `10.4126` | 〃 | 〃 | 〃 |
| `CADETS_E3` | `rob` | `b2` | `320,280` | `293` | `0.67791` | `0` (`eps=0`) | `11.6293` | `11.6293` | 〃 | 〃 | 〃 |
| `CADETS_E3` | `rob` | `b3` | `256,083` | `257` | `0.53955` | `0` (`eps=0`) | `8.9037` | `8.9037` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E3` | `std` | `b0` | `68,854` | `66` | `0.13478` | `0` (`eps=0`) | `1.5202` | `2.1867` | `3.770` / `3.704` | `0/2/3/1` (tau:b1) | `3.747`/`3.493` (`6`/`6`) |
| `CLEARSCOPE_E3` | `std` | `b1` | `52,319` | `64` | `0.12841` | `0` (`eps=0`) | `3.8943` | `3.7044` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E3` | `std` | `b2` | `32,843` | `51` | `0.19074` | `0` (`eps=0`) | `3.9139` | `3.4979` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E3` | `std` | `b3` | `51,633` | `52` | `0.14192` | `0` (`eps=0`) | `3.6003` | `3.4876` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E3` | `rob` | `b0` | `68,854` | `66` | `0.16192` | `0` (`eps=0`) | `3.5010` | `5.0361` | `8.489` / `8.156` | `0/3/2/1` (tau:b1) | `8.329`/`7.694` (`6`/`6`) |
| `CLEARSCOPE_E3` | `rob` | `b1` | `52,319` | `48` | `0.19383` | `0` (`eps=0`) | `9.0426` | `8.1564` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E3` | `rob` | `b2` | `32,843` | `47` | `0.29368` | `0` (`eps=0`) | `8.5592` | `7.5745` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E3` | `rob` | `b3` | `51,633` | `52` | `0.17660` | `0` (`eps=0`) | `8.0984` | `7.8144` | 〃 | 〃 | 〃 |
| `THEIA_E5` | `std` | `b0` | `2,215,860` | `256` | `0.53251` | `0` (`eps=0`) | `2.6248` | `2.6248` | `9.983` / `11.906` | `0/6/0/0` (tau:b1) | `2.750`/`2.752` (`3029`/`3029`) |
| `THEIA_E5` | `std` | `b1` | `1,819,284` | `1,810` | `0.17353` | `0` (`eps=0`) | `11.9063` | `11.9063` | 〃 | 〃 | 〃 |
| `THEIA_E5` | `std` | `b2` | `2,872,546` | `256` | `0.53251` | `0` (`eps=0`) | `2.7347` | `2.7347` | 〃 | 〃 | 〃 |
| `THEIA_E5` | `std` | `b3` | `3,102,535` | `256` | `0.53251` | `0` (`eps=0`) | `2.7655` | `2.7686` | 〃 | 〃 | 〃 |
| `THEIA_E5` | `rob` | `b0` | `2,215,860` | `256` | `0.64282` | `0` (`eps=0`) | `6.0443` | `6.0443` | `23.350` / `27.878` | `0/6/0/0` (tau:b1) | `6.332`/`6.336` (`3029`/`3029`) |
| `THEIA_E5` | `rob` | `b1` | `1,819,284` | `1,810` | `0.16970` | `0` (`eps=0`) | `27.8781` | `27.8781` | 〃 | 〃 | 〃 |
| `THEIA_E5` | `rob` | `b2` | `2,872,546` | `256` | `0.64282` | `0` (`eps=0`) | `6.2970` | `6.2970` | 〃 | 〃 | 〃 |
| `THEIA_E5` | `rob` | `b3` | `3,102,535` | `256` | `0.64282` | `0` (`eps=0`) | `6.3678` | `6.3750` | 〃 | 〃 | 〃 |
| `CADETS_E5` | `std` | `b0` | `11,174,195` | `7,904` | `0.32787` | `0` (`eps=0`) | `5.8102` | `5.8102` | `5.810` / `7.019` | `4/2/0/0` (tau:b1) | `5.749`/`5.749` (`14`/`14`) |
| `CADETS_E5` | `std` | `b1` | `11,728,327` | `7,733` | `0.33923` | `0` (`eps=0`) | `7.0191` | `7.0191` | 〃 | 〃 | 〃 |
| `CADETS_E5` | `std` | `b2` | `9,325,841` | `6,564` | `0.34630` | `0` (`eps=0`) | `5.6708` | `5.6708` | 〃 | 〃 | 〃 |
| `CADETS_E5` | `std` | `b3` | `9,204,822` | `6,307` | `0.34556` | `0` (`eps=0`) | `5.6878` | `5.6878` | 〃 | 〃 | 〃 |
| `CADETS_E5` | `rob` | `b0` | `11,174,195` | `7,904` | `0.36079` | `0` (`eps=0`) | `12.8197` | `12.8197` | `12.820` / `15.502` | `4/2/0/0` (tau:b1) | `12.762`/`12.762` (`14`/`14`) |
| `CADETS_E5` | `rob` | `b1` | `11,728,327` | `7,733` | `0.36662` | `0` (`eps=0`) | `15.5021` | `15.5021` | 〃 | 〃 | 〃 |
| `CADETS_E5` | `rob` | `b2` | `9,325,841` | `6,564` | `0.36966` | `0` (`eps=0`) | `12.6911` | `12.6911` | 〃 | 〃 | 〃 |
| `CADETS_E5` | `rob` | `b3` | `9,204,822` | `6,307` | `0.37060` | `0` (`eps=0`) | `12.7042` | `12.7042` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E5` | `std` | `b0` | `4,615` | `50` | `0.00100` | `0` (`eps=1`) | `1663.4878` | `1660.6932` | `1632.946` / `1660.693` | `6/0/0/0` (tau:b0) | `0.554`/`0.556` (`2320`/`2320`) |
| `CLEARSCOPE_E5` | `std` | `b1` | `8,343` | `291` | `0.17407` | `0` (`eps=0`) | `0.5219` | `0.5234` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E5` | `std` | `b2` | `8,363` | `293` | `0.17289` | `0` (`eps=0`) | `0.5457` | `0.5484` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E5` | `std` | `b3` | `8,424` | `293` | `0.17289` | `0` (`eps=0`) | `0.5631` | `0.5631` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E5` | `rob` | `b0` | `4,615` | `50` | `0.00100` | `1` (`eps=1`) | `3830.3338` | `3823.8973` | `3760.008` / `3823.897` | `6/0/0/0` (tau:b0) | `1.277`/`1.280` (`2320`/`2`) |
| `CLEARSCOPE_E5` | `rob` | `b1` | `8,343` | `28` | `2.13078` | `0` (`eps=0`) | `1.2019` | `1.2055` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E5` | `rob` | `b2` | `8,363` | `28` | `2.13078` | `0` (`eps=0`) | `1.2566` | `1.2629` | 〃 | 〃 | 〃 |
| `CLEARSCOPE_E5` | `rob` | `b3` | `8,424` | `28` | `2.13078` | `0` (`eps=0`) | `1.2968` | `1.2968` | 〃 | 〃 | 〃 |

### 2.2 全 30 格四折退化块（`fb=1` 或 `sigma<=1e-3`）与新阈值全 OOF 超阈数汇总（原预算 `= 5`）

| 数据集 | `std` `eps<=1e-3` 块数 | `rob` `fb=1` 块数 | `S4_std_pooled` 全OOF超阈 (中位/范围) | `S4_std_med_all` 全OOF超阈 (非FB超阈) | `S4_rob_pooled` 全OOF超阈 | `S4_rob_med_all` 全OOF超阈 (非FB超阈) | `S4_rob_dropFB` 全OOF超阈 (非FB超阈) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `THEIA_E3` | `0/20` | `0/20` | `5.0` (`5–5`) | `11.0` (`8–13`) (`11.0` (`8–13`)) | `5.0` (`5–5`) | `13.0` (`8–19`) (`13.0` (`8–19`)) | `13.0` (`8–19`) (`13.0` (`8–19`)) |
| `CADETS_E3` | `0/20` | `0/20` | `2.0` (`0–2`) | `151.0` (`89–207`) (`151.0` (`89–207`)) | `2.0` (`0–2`) | `124.0` (`101–177`) (`124.0` (`101–177`)) | `124.0` (`101–177`) (`124.0` (`101–177`)) |
| `CLEARSCOPE_E3` | `0/20` | `0/20` | `5.0` (`5–5`) | `6.0` (`6–8`) (`6.0` (`6–8`)) | `5.0` (`5–5`) | `6.0` (`6–8`) (`6.0` (`6–8`)) | `6.0` (`6–8`) (`6.0` (`6–8`)) |
| `THEIA_E5` | `0/20` | `0/20` | `5.0` (`5–5`) | `2925.0` (`2674–3087`) (`2925.0` (`2674–3087`)) | `5.0` (`5–5`) | `2924.0` (`2674–3087`) (`2924.0` (`2674–3087`)) | `2924.0` (`2674–3087`) (`2924.0` (`2674–3087`)) |
| `CADETS_E5` | `0/20` | `0/20` | `0.0` (`0–2`) | `12.0` (`7–14`) (`12.0` (`7–14`)) | `0.0` (`0–2`) | `12.0` (`7–14`) (`12.0` (`7–14`)) | `12.0` (`7–14`) (`12.0` (`7–14`)) |
| `CLEARSCOPE_E5` | `5/20` | `5/20` | `5.0` (`5–5`) | `2323.0` (`1571–2333`) (`2323.0` (`1571–2333`)) | `5.0` (`5–5`) | `2323.0` (`1571–2333`) (`1.0` (`1–3`)) | `2323.0` (`1571–2334`) (`2.0` (`1–3`)) |

**关键塌缩机制结论**：
- **`THEIA_E5`**：VAL 高分良性突发集中在单个块（`b1`），导致 `b1` 留出时拟合集（`b0+b2+b3`）尾部缺失、`sigma` 骤降 ~4×（如 S0 `std`: `0.5325 → 0.1588`；`rob`: `0.6428 → 0.1697`），使 `b1` 的 OOF 分数系统性虚高并包揽混池 top-6，将混池阈值拉爆至 TEST 峰值之上（致 `0/0` 零检出）。改用块中位数 `median_all` 后，单块异常被自然过滤，无需 `fb=1` 标记即可恢复正常尺度。
- **`CLEARSCOPE_E5`**：VAL 总边仅 `10,053`，高分样本集中在 `b0`，导致 `b0` 拟合集（`b1+b2+b3`）尾部极平、`sigma` 触底 `0.001`（`rob` 显式标 `fb=1`，`std` 未标 `fb` 但同样触 `eps=1e-3`），使 `b0` OOF 分数炸至 `~1600–4300`；混池被 `b0` 彻底劫持（`0/0`），而 `median_all` 仅凭中位数即排除了单个爆炸块 `b0`，`median_dropFB` 进一步剔除 `b0` 使中位数落在其余 3 个正常块上。

## 3. `CADETS_E3` 中改变阈值的 VAL 边界样本类型与共源簇大小（D1 阈值迁移归因）

下表展示 `CADETS_E3` 各受影响种子（`thr(P1) != thr(P0)`）在 `H` 与 `H-no-floor` 下的 VAL OOF 边界样本（按 `P0` 池分降序前 10 名，附 `P1` 衰减后得分与共源簇大小 `m`）：

### `CADETS_E3 S0`｜`H`: `thr(P0)=4.2533 → thr(P1)=4.2533` (`Δ=+0.0000`)｜`H-no-floor`: `thr(P0)=4.2533 → thr(P1)=4.2533` (`Δ=+0.0000`)

- 本种子 `thr(P0) == thr(P1)`（top-6 边界节点均未因共源衰减 `m>1` 跌出前 6）。

### `CADETS_E3 S1`｜`H`: `thr(P0)=5.4297 → thr(P1)=4.2007` (`Δ=-1.2290`)｜`H-no-floor`: `thr(P0)=5.9041 → thr(P1)=4.5958` (`Δ=-1.3083`)

| 校准 | P0秩 | 节点类型 | 模板 (`template`) | `pool_P0` (`co_P0`) | `pool_P1` (`co_P1`) | `si` | 共源簇 `m` | 折 | 共源键摘要 |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `H` | `#1` | `Subject` | `subject:nginx` | `5.7133` (`5.7133`) | `5.7133` (`5.7133`) | `4.2007` | **`1`** | `f0` | `—` |
| `H` | `#2` | `Netflow` | `netflow:ip_pub_128_55:port_80->ip_pub_128_55:por` | `5.4864` (`5.4864`) | `4.2007` (`1.7349`) | `4.2007` | **`10`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_pub:` |
| `H` | `#3` | `Netflow` | `netflow:ip_pub_128_55:port_80->ip_pub_128_55:por` | `5.4864` (`5.4864`) | `4.2007` (`1.7349`) | `4.2007` | **`10`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_pub:` |
| `H` | `#4` | `Netflow` | `netflow:ip_self_loopback:port_23752->ip_self_loo` | `5.4297` (`5.4297`) | `4.1370` (`2.2167`) | `4.1370` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#5` | `Netflow` | `netflow:ip_self_loopback:port_21409->ip_self_loo` | `5.4297` (`5.4297`) | `4.1370` (`2.2167`) | `4.1370` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#6` | `Netflow` | `netflow:ip_self_loopback:port_15433->ip_self_loo` | `5.4297` (`5.4297`) | `4.1370` (`2.2167`) | `4.1370` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#7` | `Netflow` | `netflow:ip_self_loopback:port_26358->ip_self_loo` | `5.4297` (`5.4297`) | `4.1370` (`2.2167`) | `4.1370` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#8` | `Netflow` | `netflow:ip_self_loopback:port_16835->ip_self_loo` | `5.4297` (`5.4297`) | `4.1370` (`2.2167`) | `4.1370` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#9` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.4066` (`5.4066`) | `4.1111` (`2.7033`) | `4.1111` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#10` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.4066` (`5.4066`) | `4.1111` (`2.7033`) | `4.1111` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#1` | `Subject` | `subject:nginx` | `6.2236` (`6.2236`) | `6.2236` (`6.2236`) | `4.5958` | **`1`** | `f0` | `—` |
| `H-no-floor` | `#2` | `Netflow` | `netflow:ip_pub_128_55:port_80->ip_pub_128_55:por` | `5.9795` (`5.9795`) | `4.5958` (`1.8909`) | `4.5958` | **`10`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_pub:` |
| `H-no-floor` | `#3` | `Netflow` | `netflow:ip_pub_128_55:port_80->ip_pub_128_55:por` | `5.9795` (`5.9795`) | `4.5958` (`1.8909`) | `4.5958` | **`10`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_pub:` |
| `H-no-floor` | `#4` | `Netflow` | `netflow:ip_self_loopback:port_23752->ip_self_loo` | `5.9041` (`5.9041`) | `4.5112` (`2.4103`) | `4.5112` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#5` | `Netflow` | `netflow:ip_self_loopback:port_21409->ip_self_loo` | `5.9041` (`5.9041`) | `4.5112` (`2.4103`) | `4.5112` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#6` | `Netflow` | `netflow:ip_self_loopback:port_15433->ip_self_loo` | `5.9041` (`5.9041`) | `4.5112` (`2.4103`) | `4.5112` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#7` | `Netflow` | `netflow:ip_self_loopback:port_26358->ip_self_loo` | `5.9041` (`5.9041`) | `4.5112` (`2.4103`) | `4.5112` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#8` | `Netflow` | `netflow:ip_self_loopback:port_16835->ip_self_loo` | `5.9041` (`5.9041`) | `4.5112` (`2.4103`) | `4.5112` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#9` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.8733` (`5.8733`) | `4.4766` (`2.9367`) | `4.4766` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#10` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.8733` (`5.8733`) | `4.4766` (`2.9367`) | `4.4766` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |

### `CADETS_E3 S2`｜`H`: `thr(P0)=5.4614 → thr(P1)=4.2785` (`Δ=-1.1830`)｜`H-no-floor`: `thr(P0)=5.7307 → thr(P1)=4.5121` (`Δ=-1.2186`)

| 校准 | P0秩 | 节点类型 | 模板 (`template`) | `pool_P0` (`co_P0`) | `pool_P1` (`co_P1`) | `si` | 共源簇 `m` | 折 | 共源键摘要 |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `H` | `#1` | `Subject` | `subject:nginx` | `5.7239` (`5.7239`) | `5.7239` (`5.7239`) | `4.2785` | **`1`** | `f0` | `—` |
| `H` | `#2` | `Netflow` | `netflow:ip_self_loopback:port_12180->ip_self_loo` | `5.4997` (`5.4997`) | `5.4997` (`5.4997`) | `4.2510` | **`1`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#3` | `Netflow` | `netflow:ip_self_loopback:port_21219->ip_self_loo` | `5.4615` (`5.4615`) | `4.2131` (`2.2296`) | `4.2131` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#4` | `Netflow` | `netflow:ip_self_loopback:port_14708->ip_self_loo` | `5.4615` (`5.4615`) | `4.2131` (`2.2296`) | `4.2131` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#5` | `Netflow` | `netflow:ip_self_loopback:port_21621->ip_self_loo` | `5.4615` (`5.4615`) | `4.2131` (`2.2296`) | `4.2131` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#6` | `Netflow` | `netflow:ip_self_loopback:port_25262->ip_self_loo` | `5.4615` (`5.4615`) | `4.2131` (`2.2296`) | `4.2131` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#7` | `Netflow` | `netflow:ip_self_loopback:port_15551->ip_self_loo` | `5.4613` (`5.4613`) | `4.2131` (`2.2296`) | `4.2131` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#8` | `Netflow` | `netflow:ip_self_loopback:port_16486->ip_self_loo` | `5.4395` (`5.4395`) | `4.1933` (`2.7198`) | `4.1933` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#9` | `Netflow` | `netflow:ip_self_loopback:port_27053->ip_self_loo` | `5.4394` (`5.4394`) | `4.1933` (`2.7197`) | `4.1933` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#10` | `Netflow` | `netflow:ip_pub_128_55:port_80->ip_pub_128_55:por` | `5.3986` (`5.3986`) | `4.1426` (`1.4428`) | `4.1426` | **`14`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_pub:` |
| `H-no-floor` | `#1` | `Subject` | `subject:nginx` | `6.0093` (`6.0093`) | `6.0093` (`6.0093`) | `4.5121` | **`1`** | `f0` | `—` |
| `H-no-floor` | `#2` | `Netflow` | `netflow:ip_self_loopback:port_12180->ip_self_loo` | `5.7759` (`5.7759`) | `5.7759` (`5.7759`) | `4.4796` | **`1`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#3` | `Netflow` | `netflow:ip_self_loopback:port_25262->ip_self_loo` | `5.7307` (`5.7307`) | `4.4348` (`2.3395`) | `4.4348` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#4` | `Netflow` | `netflow:ip_self_loopback:port_21219->ip_self_loo` | `5.7307` (`5.7307`) | `4.4348` (`2.3395`) | `4.4348` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#5` | `Netflow` | `netflow:ip_self_loopback:port_21621->ip_self_loo` | `5.7307` (`5.7307`) | `4.4348` (`2.3395`) | `4.4348` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#6` | `Netflow` | `netflow:ip_self_loopback:port_14708->ip_self_loo` | `5.7307` (`5.7307`) | `4.4348` (`2.3395`) | `4.4348` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#7` | `Netflow` | `netflow:ip_self_loopback:port_15551->ip_self_loo` | `5.7305` (`5.7305`) | `4.4348` (`2.3395`) | `4.4348` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#8` | `Netflow` | `netflow:ip_self_loopback:port_16486->ip_self_loo` | `5.7048` (`5.7048`) | `4.4114` (`2.8524`) | `4.4114` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#9` | `Netflow` | `netflow:ip_self_loopback:port_27053->ip_self_loo` | `5.7046` (`5.7046`) | `4.4114` (`2.8523`) | `4.4114` | **`4`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#10` | `Netflow` | `netflow:ip_self_loopback:port_22408->ip_self_loo` | `5.6592` (`5.6592`) | `4.4348` (`2.3104`) | `4.4348` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |

### `CADETS_E3 S3`｜`H`: `thr(P0)=5.4051 → thr(P1)=4.2456` (`Δ=-1.1595`)｜`H-no-floor`: `thr(P0)=5.4051 → thr(P1)=4.2456` (`Δ=-1.1595`)

| 校准 | P0秩 | 节点类型 | 模板 (`template`) | `pool_P0` (`co_P0`) | `pool_P1` (`co_P1`) | `si` | 共源簇 `m` | 折 | 共源键摘要 |
|---|---:|---|---|---:|---:|---:|---:|---:|---|
| `H` | `#1` | `Subject` | `subject:nginx` | `5.6665` (`5.6665`) | `5.6665` (`5.6665`) | `4.2186` | **`1`** | `f0` | `—` |
| `H` | `#2` | `Netflow` | `netflow:ip_self_loopback:port_14708->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#3` | `Netflow` | `netflow:ip_self_loopback:port_25262->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#4` | `Netflow` | `netflow:ip_self_loopback:port_21219->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#5` | `Netflow` | `netflow:ip_self_loopback:port_21621->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#6` | `Netflow` | `netflow:ip_self_loopback:port_15551->ip_self_loo` | `5.4051` (`5.4051`) | `4.1146` (`2.2066`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#7` | `Netflow` | `netflow:ip_self_loopback:port_12180->ip_self_loo` | `5.4001` (`5.4001`) | `5.4001` (`5.4001`) | `4.1421` | **`1`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#8` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.3709` (`5.3709`) | `4.0730` (`1.8989`) | `4.0730` | **`8`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#9` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.3709` (`5.3709`) | `4.0730` (`1.8989`) | `4.0730` | **`8`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H` | `#10` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.3709` (`5.3709`) | `4.0730` (`1.8989`) | `4.0730` | **`8`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#1` | `Subject` | `subject:nginx` | `5.6665` (`5.6665`) | `5.6665` (`5.6665`) | `4.2186` | **`1`** | `f0` | `—` |
| `H-no-floor` | `#2` | `Netflow` | `netflow:ip_self_loopback:port_14708->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#3` | `Netflow` | `netflow:ip_self_loopback:port_25262->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#4` | `Netflow` | `netflow:ip_self_loopback:port_21219->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#5` | `Netflow` | `netflow:ip_self_loopback:port_21621->ip_self_loo` | `5.4080` (`5.4080`) | `4.1146` (`2.2078`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#6` | `Netflow` | `netflow:ip_self_loopback:port_15551->ip_self_loo` | `5.4051` (`5.4051`) | `4.1146` (`2.2066`) | `4.1146` | **`6`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#7` | `Netflow` | `netflow:ip_self_loopback:port_12180->ip_self_loo` | `5.4001` (`5.4001`) | `5.4001` (`5.4001`) | `4.1421` | **`1`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#8` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.3709` (`5.3709`) | `4.0730` (`1.8989`) | `4.0730` | **`8`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#9` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.3709` (`5.3709`) | `4.0730` (`1.8989`) | `4.0730` | **`8`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |
| `H-no-floor` | `#10` | `Netflow` | `netflow:ip_self_loopback:port_EPHEM->ip_self_loo` | `5.3709` (`5.3709`) | `4.0730` (`1.8989`) | `4.0730` | **`8`** | `f0` | `actor=subject:nginx|rel=EVENT_WRITE|inflow=0|cat=net:ip_self` |

### `CADETS_E3 S4`｜`H`: `thr(P0)=4.3778 → thr(P1)=4.3778` (`Δ=+0.0000`)｜`H-no-floor`: `thr(P0)=4.7531 → thr(P1)=4.7531` (`Δ=+0.0000`)

- 本种子 `thr(P0) == thr(P1)`（top-6 边界节点均未因共源衰减 `m>1` 跌出前 6）。

## 4. 弱集（`CLEARSCOPE_E3` & `CADETS_E5`，10 格）逐种子误报解剖与跨种子重叠分析

### 4.1 按 UUID 比较 `P0` 与 `P1`（`H` 与 `H-no-floor`）的新增、消失、共同告警及类型×层级分解

| 数据集 | 种子 | 校准 | `P0` TP/FP (`S/F/N` FP; `T1/T2` FP) | `P1` TP/FP (`S/F/N` FP; `T1/T2` FP) | 新增 `P1-P0` (TP/FP) | 消失 `P0-P1` (TP/FP, 类型) | 共同 `P0∩P1` (TP/FP) |
|---|---:|---|---|---|---|---|---|
| `CLEARSCOPE_E3` | `S0` | `H` | `0/8` (`8/0/0`; `8/0`) | `0/8` (`8/0/0`; `8/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `0/8` |
| `CLEARSCOPE_E3` | `S0` | `H-no-floor` | `0/8` (`8/0/0`; `8/0`) | `0/8` (`8/0/0`; `8/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `0/8` |
| `CLEARSCOPE_E3` | `S1` | `H` | `0/158` (`28/130/0`; `158/0`) | `0/158` (`28/130/0`; `158/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `0/158` |
| `CLEARSCOPE_E3` | `S1` | `H-no-floor` | `0/158` (`28/130/0`; `158/0`) | `0/158` (`28/130/0`; `158/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `0/158` |
| `CLEARSCOPE_E3` | `S2` | `H` | `2/160` (`12/148/0`; `160/0`) | `2/160` (`12/148/0`; `160/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `2/160` |
| `CLEARSCOPE_E3` | `S2` | `H-no-floor` | `2/160` (`12/148/0`; `160/0`) | `2/160` (`12/148/0`; `160/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `2/160` |
| `CLEARSCOPE_E3` | `S3` | `H` | `2/163` (`17/146/0`; `163/0`) | `2/163` (`17/146/0`; `163/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `2/163` |
| `CLEARSCOPE_E3` | `S3` | `H-no-floor` | `2/163` (`17/146/0`; `163/0`) | `2/163` (`17/146/0`; `163/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `2/163` |
| `CLEARSCOPE_E3` | `S4` | `H` | `2/180` (`31/149/0`; `180/0`) | `2/180` (`31/149/0`; `180/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `2/180` |
| `CLEARSCOPE_E3` | `S4` | `H-no-floor` | `2/180` (`31/149/0`; `180/0`) | `2/180` (`31/149/0`; `180/0`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `2/180` |
| `CADETS_E5` | `S0` | `H` | `6/39` (`13/0/26`; `32/7`) | `6/39` (`13/0/26`; `32/7`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `6/39` |
| `CADETS_E5` | `S0` | `H-no-floor` | `6/39` (`13/0/26`; `32/7`) | `6/39` (`13/0/26`; `32/7`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `6/39` |
| `CADETS_E5` | `S1` | `H` | `6/38` (`13/0/25`; `31/7`) | `6/32` (`13/0/19`; `25/7`) | `0/0` | `0/6` (`S:0,F:0,N:6`) | `6/32` |
| `CADETS_E5` | `S1` | `H-no-floor` | `6/38` (`13/0/25`; `31/7`) | `6/32` (`13/0/19`; `25/7`) | `0/0` | `0/6` (`S:0,F:0,N:6`) | `6/32` |
| `CADETS_E5` | `S2` | `H` | `6/37` (`13/0/24`; `29/8`) | `6/32` (`13/0/19`; `24/8`) | `0/0` | `0/5` (`S:0,F:0,N:5`) | `6/32` |
| `CADETS_E5` | `S2` | `H-no-floor` | `6/37` (`13/0/24`; `29/8`) | `6/32` (`13/0/19`; `24/8`) | `0/0` | `0/5` (`S:0,F:0,N:5`) | `6/32` |
| `CADETS_E5` | `S3` | `H` | `6/43` (`16/2/25`; `34/9`) | `6/43` (`16/2/25`; `34/9`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `6/43` |
| `CADETS_E5` | `S3` | `H-no-floor` | `6/43` (`16/2/25`; `34/9`) | `6/43` (`16/2/25`; `34/9`) | `0/0` | `0/0` (`S:0,F:0,N:0`) | `6/43` |
| `CADETS_E5` | `S4` | `H` | `6/37` (`13/0/24`; `30/7`) | `6/35` (`13/0/22`; `28/7`) | `0/0` | `0/2` (`S:0,F:0,N:2`) | `6/35` |
| `CADETS_E5` | `S4` | `H-no-floor` | `6/37` (`13/0/24`; `30/7`) | `6/35` (`13/0/22`; `28/7`) | `0/0` | `0/2` (`S:0,F:0,N:2`) | `6/35` |

### 4.2 `D1` 触发数（`m>1`）、衰减跌破阈值数、阈值重估重新越线数与头部共源簇

| 数据集 | 种子 | `m>1` 协作节点 (总/FP) | `H`: `m>1`且超`thr_P0` (总/FP) | `H`: D1跌破`thr_P0` (总/FP) | `H`: 重估再越`thr_P1` (总/FP) | 头部共源簇 (`actor \| rel \| cat`, `max_m`, 超`P0`→存`P1` FP) |
|---|---:|---:|---:|---:|---:|---|
| `CLEARSCOPE_E3` | `S0` | `214/195` | `0/0` | `0/0` | `0/0` | `subject:org.mozilla.fenn|EVENT_OPEN|file:/data/data/or` m=211 (0→0) |
| `CLEARSCOPE_E3` | `S1` | `36/36` | `0/0` | `0/0` | `0/0` | `subject:org.mozilla.fenn|EVENT_OPEN|file:/data/data/or` m=36 (0→0) |
| `CLEARSCOPE_E3` | `S2` | `36/36` | `0/0` | `0/0` | `0/0` | `subject:org.mozilla.fenn|EVENT_OPEN|file:/data/data/or` m=36 (0→0) |
| `CLEARSCOPE_E3` | `S3` | `39/39` | `0/0` | `0/0` | `0/0` | `subject:org.mozilla.fenn|EVENT_OPEN|file:/data/data/or` m=36 (0→0) |
| `CLEARSCOPE_E3` | `S4` | `45/45` | `0/0` | `0/0` | `0/0` | `subject:org.mozilla.fenn|EVENT_OPEN|file:/data/data/or` m=36 (0→0); `subject:org.mozilla.fenn|EVENT_OPEN|file:/data/data/or` m=7 (0→0) |
| `CADETS_E5` | `S0` | `16/16` | `16/16` | `0/0` | `0/0` | `subject:nginx|EVENT_RECVFROM|net:ip_self_loopba` m=3 (3→3); `subject:nginx|EVENT_RECVFROM|net:ip_pub:port_EP` m=3 (3→3) |
| `CADETS_E5` | `S1` | `17/17` | `17/17` | `6/6` | `0/0` | `subject:nginx|EVENT_RECVFROM|net:ip_self_loopba` m=3 (3→3); `subject:nginx|EVENT_CONNECT|net:ip_pub:port_EP` m=3 (3→0) |
| `CADETS_E5` | `S2` | `17/17` | `16/16` | `5/5` | `0/0` | `subject:nginx|EVENT_RECVFROM|net:ip_self_loopba` m=3 (3→3); `subject:nginx|EVENT_CONNECT|net:ip_pub:port_EP` m=3 (3→0) |
| `CADETS_E5` | `S3` | `14/14` | `14/14` | `0/0` | `0/0` | `subject:nginx|EVENT_RECVFROM|net:ip_self_loopba` m=3 (3→3); `subject:nginx|EVENT_RECVFROM|net:ip_pub:port_EP` m=3 (3→3) |
| `CADETS_E5` | `S4` | `17/17` | `16/16` | `2/2` | `0/0` | `subject:nginx|EVENT_RECVFROM|net:ip_pub:port_EP` m=3 (3→3); `subject:nginx|EVENT_RECVFROM|net:ip_self_loopba` m=3 (3→3) |

### 4.3 `CLEARSCOPE_E3` 跨种子（S0 vs S1–S4）误报 UUID / 模板重叠率与 S1–S4 爆表归因

- **全 FP UUID 集合统计（`P1/H`，5 种子）**：
  - `S0`: `8` FP（File=`0`）；`S1–S4`: `158/160/163/180` FP（File=`130/148/146/149`）。
  - `S1–S4` 全 FP 并集 = **`186`**，4 种子共同交集 = **`136`**（交/并比 = **`73.1%`**）；其中 **File FP 并集 = `152`**，**4 种子共同交集 = `129`**（交/并比 = **`84.9%`**）！
  - `S0 ∩ (S1–S4 并集)` = **`8/8`**（S0 的 8 个 Subject FP 有 `8` 个也在 S1–S4 中）。
  - **模板级**：`S1–S4` FP 模板并集 = `11`，4 种子共同模板交集 = `8`（`72.7%`）。

**两两 Jaccard 重叠矩阵（左：FP UUID Jaccard；右：FP 模板 Jaccard）**：

| 种子 | `S0` | `S1` | `S2` | `S3` | `S4` |
|---|---|---|---|---|---|
| `S0` | `1.000` / `1.000` | `0.031` / `0.333` | `0.050` / `0.273` | `0.049` / `0.333` | `0.044` / `0.300` |
| `S1` | `0.031` / `0.333` | `1.000` / `1.000` | `0.757` / `0.818` | `0.773` / `0.800` | `0.878` / `0.900` |
| `S2` | `0.050` / `0.273` | `0.757` / `0.818` | `1.000` / `1.000` | `0.958` / `0.818` | `0.838` / `0.909` |
| `S3` | `0.049` / `0.333` | `0.773` / `0.800` | `0.958` / `0.818` | `1.000` / `1.000` | `0.854` / `0.900` |
| `S4` | `0.044` / `0.300` | `0.878` / `0.900` | `0.838` / `0.909` | `0.854` / `0.900` | `1.000` / `1.000` |

**`CLEARSCOPE_E3` 跨种子高频 FP 模板 Top-10**：

| 实体类型::模板 | `S0` | `S1` | `S2` | `S3` | `S4` | 5 种子累计 |
|---|---:|---:|---:|---:|---:|---:|
| `File::file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.defa` | `0` | `125` | `141` | `141` | `143` | **`550`** |
| `Subject::subject:com.android.browser` | `2` | `25` | `4` | `8` | `25` | **`64`** |
| `Subject::subject:org.mozilla.fennec_firefox_dev` | `4` | `2` | `6` | `7` | `4` | **`23`** |
| `Subject::subject:com.android.quicksearchbox` | `2` | `1` | `2` | `2` | `2` | **`9`** |
| `File::file:/data/data/org.mozilla.fennec_firefox_dev/files/mozilla/nz988` | `0` | `1` | `1` | `1` | `1` | **`4`** |
| `File::file:/data/data/org.mozilla.fennec_firefox_dev/files/mozilla/nz988` | `0` | `1` | `1` | `1` | `1` | **`4`** |
| `File::file:/data/data/org.mozilla.fennec_firefox_dev/files/mozilla/nz988` | `0` | `1` | `1` | `1` | `1` | **`4`** |
| `File::file:/data/data/org.mozilla.fennec_firefox_dev/cache/icons/<HEX>.0` | `0` | `1` | `1` | `1` | `1` | **`4`** |
| `File::file:/data/data/org.mozilla.fennec_firefox_dev/files/mozilla/nz988` | `0` | `1` | `1` | `0` | `1` | **`3`** |
| `File::file:/data/data/org.mozilla.fennec_firefox_dev/cache/nz9885vc.defa` | `0` | `0` | `1` | `1` | `1` | **`3`** |

**`S0` 为何 0 File FP 而 `S1–S4` 爆出 130–149 File FP？（对 5 种子并集 File 告警实体逐种子解剖）**：

| 种子 | `tw` | `thr(P1/H)` | 并集 File 实体数 | 达到 `max_q >= tw` | 达到 `co_raw > 0` | 达到 `co_d1 > thr` (`t1_pre`) | 被 V1 否决 (`u<0.99`) | 最终发射 | 并集 File `max_co_d1` 中位数 | 并集 File `max_raw_s2` 中位数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S0` | `1.9851` | `3.8192` | `154` | `118` | `152` | `0` | `0` | **`0`** | `3.6084` | `0.6706` |
| `S1` | `1.9881` | `3.7381` | `154` | `21` | `134` | `130` | `0` | **`130`** | `4.2789` | `0.5743` |
| `S2` | `1.9798` | `3.7410` | `154` | `53` | `152` | `150` | `0` | **`150`** | `19.2954` | `0.5176` |
| `S3` | `1.9845` | `3.3506` | `154` | `85` | `152` | `150` | `2` | **`148`** | `20.2589` | `0.6614` |
| `S4` | `1.9834` | `3.7387` | `154` | `118` | `154` | `151` | `0` | **`151`** | `11.7016` | `0.5727` |

## 5. 弱集（`CLEARSCOPE_E3` & `CADETS_E5`）逐闭窗 GT 漏检漏斗与已见主体 Tier-2 潜力

### 5.1 逐种子闭窗同窗止步漏斗（`P1/H`，预测冻结后关联 GT，无跨窗拼接）

| 数据集 | 种子 | GT 总数 | 裸 F2 排名 ≤100 / ≤500 / 中位秩 | S0: 未达`tw` | S1: 达`tw`无M1b | S2: `0<co<=thr` | S3: D1扼杀 | S4: V1否决 | S5: Seen阻断T2 | S6: 命中TP |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `CLEARSCOPE_E3` | `S0` | `41` | `0 / 1 / #56,450` | `18` | `1` | `22` | `0` | `0` | `0` | `0` |
| `CLEARSCOPE_E3` | `S1` | `41` | `0 / 1 / #64,193` | `16` | `6` | `19` | `0` | `0` | `0` | `0` |
| `CLEARSCOPE_E3` | `S2` | `41` | `0 / 1 / #62,047` | `13` | `6` | `20` | `0` | `0` | `0` | `2` |
| `CLEARSCOPE_E3` | `S3` | `41` | `0 / 0 / #61,563` | `19` | `0` | `20` | `0` | `0` | `0` | `2` |
| `CLEARSCOPE_E3` | `S4` | `41` | `0 / 1 / #60,290` | `2` | `17` | `20` | `0` | `0` | `0` | `2` |
| `CADETS_E5` | `S0` | `123` | `9 / 12 / #1,826,887` | `108` | `7` | `2` | `0` | `0` | `0` | `6` |
| `CADETS_E5` | `S1` | `123` | `8 / 12 / #1,808,757` | `108` | `7` | `2` | `0` | `0` | `0` | `6` |
| `CADETS_E5` | `S2` | `123` | `6 / 11 / #1,812,837` | `108` | `7` | `2` | `0` | `0` | `0` | `6` |
| `CADETS_E5` | `S3` | `123` | `10 / 12 / #1,816,236` | `107` | `7` | `3` | `0` | `0` | `0` | `6` |
| `CADETS_E5` | `S4` | `123` | `8 / 12 / #1,823,086` | `107` | `8` | `2` | `0` | `0` | `0` | `6` |

### 5.2 按实体类型（Subject / File / Netflow）拆分的 GT 止步分布（5 种子均值）

| 数据集 | 实体类型 | 5s 均 GT 数 | S0未达`tw` | S1无M1b | S2`co<=thr` | S3 D1扼杀 | S4 V1否决 | S5 Seen阻断T2 | S6命中TP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `CLEARSCOPE_E3` | `Subject` | `1.0` | `0.0` | `0.2` | `0.8` | `0.0` | `0.0` | `0.0` | `0.0` |
| `CLEARSCOPE_E3` | `File` | `40.0` | `13.6` | `5.8` | `19.4` | `0.0` | `0.0` | `0.0` | `1.2` |
| `CADETS_E5` | `Subject` | `105.0` | `98.4` | `0.6` | `0.0` | `0.0` | `0.0` | `0.0` | `6.0` |
| `CADETS_E5` | `File` | `9.0` | `6.8` | `0.0` | `2.2` | `0.0` | `0.0` | `0.0` | `0.0` |
| `CADETS_E5` | `Netflow` | `9.0` | `2.4` | `6.6` | `0.0` | `0.0` | `0.0` | `0.0` | `0.0` |

### 5.3 “未发射且同窗满足其余全部 `Tier-2` 条件的已见主体”潜在新增 TP 与 FP

> 说明：源码中 Tier-2 门控条件为 `~t1_pre & is_subject & (~tv_cat_seen[node_cat_id]) & (si > tau) & (si > 0)`。下表统计严格同一闭窗内仅因 `tv_cat_seen == True` 被阻断且全期未发射的已见主体：

| 数据集 | 种子 | `P1/H` 潜在新增 TP | `P1/H` 潜在新增 FP | `P1/H` 潜在精确率 | `P1/H-no-floor` 潜在 TP / FP | 头部潜在新增 FP 模板（`P1/H`） |
|---|---:|---:|---:|---:|---:|---|
| `CLEARSCOPE_E3` | `S0` | **`0`** | `3` | `0.0000` | `0 / 2` | `subject:org.mozilla.fennec_firef`(2), `subject:com.android.systemui`(1) |
| `CLEARSCOPE_E3` | `S1` | **`0`** | `2` | `0.0000` | `0 / 2` | `subject:com.android.systemui`(1), `subject:com.android.browser`(1) |
| `CLEARSCOPE_E3` | `S2` | **`0`** | `293` | `0.0000` | `0 / 293` | `subject:org.mozilla.fennec_firef`(280), `subject:com.android.systemui`(12), `subject:com.android.email`(1) |
| `CLEARSCOPE_E3` | `S3` | **`0`** | `73` | `0.0000` | `0 / 73` | `subject:org.mozilla.fennec_firef`(38), `subject:com.android.browser`(19), `subject:com.android.systemui`(12) |
| `CLEARSCOPE_E3` | `S4` | **`0`** | `10` | `0.0000` | `0 / 10` | `subject:com.android.systemui`(7), `subject:com.android.deskclock`(1), `subject:com.android.browser`(1) |
| `CADETS_E5` | `S0` | **`0`** | `1` | `0.0000` | `0 / 1` | `subject:make`(1) |
| `CADETS_E5` | `S1` | **`0`** | `1` | `0.0000` | `0 / 1` | `subject:make`(1) |
| `CADETS_E5` | `S2` | **`0`** | `4` | `0.0000` | `0 / 4` | `subject:sendmail`(2), `subject:make`(1), `subject:python3.6`(1) |
| `CADETS_E5` | `S3` | **`0`** | `2` | `0.0000` | `0 / 2` | `subject:make`(1), `subject:python3.6`(1) |
| `CADETS_E5` | `S4` | **`0`** | `2` | `0.0000` | `0 / 2` | `subject:make`(1), `subject:pkg`(1) |

### 5.4 `CADETS_E5` 5 种子 GT 命中并集与全漏检统计（`P1/H`）

- **逐种子 TP / FN**：S0: TP=6/FN=117, S1: TP=6/FN=117, S2: TP=6/FN=117, S3: TP=6/FN=117, S4: TP=6/FN=117
- **5 种子命中并集**：**`6/123`**（5 种子共同命中交集 = `6`）
- **5 种子均未命中数**：**`117/123`**（`95.12%`）

**`CADETS_E5` 5 种子命中并集实体明细**：

| GT UUID | 类型 | 模板 | 所属场景 | 命中种子数 | S0 裸 F2 排名 |
|---|---|---|---|---:|---:|
| `00C2CE8C-7043-11E9-B41B-D4AE52C1DBD3` | `Subject` | `subject:php-fpm` | `node_Nginx_Drakon_APT_17` | `5/5` | `#180` |
| `00F33638-7043-11E9-B41B-D4AE52C1DBD3` | `Subject` | `subject:nginx` | `node_Nginx_Drakon_APT` | `5/5` | `#24` |
| `1E2E3C6D-77E5-11E9-A28B-D4AE52C1DBD3` | `Subject` | `subject:nginx` | `node_Nginx_Drakon_APT_17` | `5/5` | `#42` |
| `444EDBB8-77E4-11E9-B41B-D4AE52C1DBD3` | `Subject` | `subject:nginx` | `node_Nginx_Drakon_APT_17` | `5/5` | `#71` |
| `B388B6DF-7042-11E9-A28B-D4AE52C1DBD3` | `Subject` | `subject:php-fpm` | `node_Nginx_Drakon_APT_17` | `5/5` | `#181` |
| `B3BE35BB-7042-11E9-A28B-D4AE52C1DBD3` | `Subject` | `subject:nginx` | `node_Nginx_Drakon_APT` | `5/5` | `#25` |
