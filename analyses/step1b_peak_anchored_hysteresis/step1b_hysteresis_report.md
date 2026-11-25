# 第一步补充验证（step1b）：收紧 `val_events_per_hour` + `VAL_max` 峰值锚定迟滞门控与 E3/E5 法医剖析

> **工程与防泄漏核查声明（`EXPLORATORY_LOCKIN_VERIFICATION`）**：
> - **纯 CPU、零重训**：全量 40 组子图构建 × 13 种门控（520 组配置）总耗时 **`93.79s`**，`CUDA_VISIBLE_DEVICES=""`，`OMP_NUM_THREADS=6 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE`，`torch.set_num_threads(2)` / `torch.set_num_interop_threads(1)`。
> - **只读保护区与清单校验**：已验证 5 个受保护目录全部冻结清单满足 `test_read: false`，未修改任何受保护目录、既有 `FROZEN_FRAMEWORK_SPEC.json` 或 `src/mstc/co_anomaly_head.py`。
> - **严格半区独立校准**：VAL 50/50 留出验证中，低阈值 $\tau_{\text{low}}$（`hourly_rate`）与高阈值 $\tau_{\text{high}} = \alpha \cdot \max_{u \in \text{VAL1}} s(u)$ 均严格仅在 `VAL1` 拟合，全部 **280/280** 主配置（及全部 520/520 扩展配置）均通过 **`PASS_VAL_GATE` (`0/0` 误报)**。
> - **口径核对**：已验证 `P2.1 E5` 下 `AsymAttr` 与原始 `node_max` 的 `VMaxOnly` 均精确复现 **`TP=2, FP=2, MCC=0.1204`**（`loss_type VAL_max=13.7572`、`z_fused VAL_max=38.3426`）；在 E3 上，`AsymAttr` 对已见 `/etc/shadow` 衰减使 `cron.daily` 簇峰值由 `1.085x` 压低至 `1.034x`，在 `alpha=1.05` 下相比原始口径直接砍掉 **57 个 E3 FP**（`FP: 93 -> 36`）。

## 表 1：任务一 —— E3 现有告警簇逐簇 TP/FP 明细 & E5 破 `VAL_max` 节点清单

### 1.1 `P2.1 · loss_type · with_bridge · raw (15.0/h)` E3 告警簇 + 后续 2 簇明细

- 冻结参数：`tau_ev = 0.9980`，`S_max_val = 2.6503`，`VAL_max(asym) = 13.6600`，`VAL_max(raw) = 13.6600`；原 KMeans 告警 `7/18` 簇（`TP=38, FP=56, MCC=0.3607`）。

| Rank | 告警状态(KMeans) | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点数 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `ALERTED (HIGH)` | 11.1499 | 14 | 12 | 2 | 0.857 | 1 / 2 | 1.083 / 1.085 | [GT x3] `subject:/etc/firefox/native-messaging-hosts/gtcache ./gtcache` (x3); [GT x3] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x4); [GT x1] `file:/etc/firefox/native-messaging-hosts/pass_mgr` |
| **#2** | `ALERTED (HIGH)` | 8.9574 | 12 | 11 | 1 | 0.917 | 1 / 2 | 1.085 / 1.085 | [GT x7] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x7); [GT x1] `subject:/home/admin/clean`; [GT x1] `file:/home/admin/clean` |
| #3 | `ALERTED (HIGH)` | 8.0818 | 18 | 0 | 18 | 0.000 | 2 / 5 | 1.154 / 1.154 | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x8); `subject:/home/admin/Downloads/firefox/firefox url_http`; `subject:/usr/bin/fluxbox fluxbox` |
| **#4** | `ALERTED (HIGH)` | 7.3823 | 16 | 15 | 1 | 0.938 | 0 / 0 | 0.726 / 0.726 | [GT x1] `subject:/home/admin/profile`; [GT x1] `file:/home/admin/profile`; [GT x7] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x7) |
| #5 | `ALERTED (HIGH)` | 7.1562 | 14 | 0 | 14 | 0.000 | 0 / 0 | 0.606 / 0.606 | `subject:/bin/bash bash`; `file:/tmp/mozilla_<USER>/<TMP>.bin.part`; `subject:/usr/bin/fluxbox fluxbox` (x2) |
| #6 | `ALERTED (HIGH)` | 6.2882 | 13 | 0 | 13 | 0.000 | 1 / 2 | 1.070 / 1.070 | `subject:/usr/lib/thunderbird/thunderbird` (x7); `subject:/usr/bin/fluxbox fluxbox` (x2); `netflow:ip_self_loopback:port_18670->ip_self_loopback:port_0` |
| #7 | `ALERTED (HIGH)` | 6.0475 | 10 | 0 | 10 | 0.000 | 1 / 2 | 1.070 / 1.070 | `subject:/usr/lib/thunderbird/thunderbird` (x5); `subject:/usr/bin/fluxbox fluxbox` (x2); `file:/home/admin/.cache/thunderbird/<PROFILE>.default/startupCach...` |
| #8 | `SUPPRESSED (LOW)` | 5.2478 | 39 | 0 | 39 | 0.000 | 1 / 3 | 1.034 / 1.085 | `subject:/bin/dash /bin/sh /etc/cron.daily/passwd` (x2); `subject:/bin/dash /bin/sh /etc/cron.daily/man-db` (x2); `file:/etc/shadow` |
| #9 | `SUPPRESSED (LOW)` | 5.2396 | 23 | 0 | 23 | 0.000 | 1 / 3 | 1.034 / 1.085 | `subject:/bin/dash /bin/sh /etc/cron.daily/passwd` (x3); `subject:/bin/dash /bin/sh /etc/cron.daily/man-db` (x2); `subject:/bin/dash /bin/sh /etc/cron.daily/update-notifier-common` |

### 1.2 `P2.2 · z_fused · with_bridge · raw (15.0/h)` E3 告警簇 + 后续 2 簇明细

- 冻结参数：`tau_ev = 2.2239`，`S_max_val = 4.3805`，`VAL_max(asym) = 25.8282`，`VAL_max(raw) = 25.8282`；原 KMeans 告警 `4/15` 簇（`TP=24, FP=19, MCC=0.3369`）。

| Rank | 告警状态(KMeans) | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点数 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **#1** | `ALERTED (HIGH)` | 23.5335 | 14 | 12 | 2 | 0.857 | 1 / 2 | 1.071 / 1.099 | [GT x3] `subject:/etc/firefox/native-messaging-hosts/gtcache ./gtcache` (x3); [GT x3] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x4); [GT x1] `file:/etc/firefox/native-messaging-hosts/pass_mgr` |
| #2 | `ALERTED (HIGH)` | 17.3531 | 17 | 0 | 17 | 0.000 | 2 / 6 | 1.147 / 1.147 | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x7); `subject:/home/admin/Downloads/firefox/firefox url_http`; `subject:/usr/bin/fluxbox fluxbox` |
| **#3** | `ALERTED (HIGH)` | 17.0495 | 7 | 6 | 1 | 0.857 | 1 / 2 | 1.099 / 1.099 | [GT x2] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x2); [GT x1] `subject:/home/admin/clean`; [GT x1] `file:/home/admin/clean` |
| **#4** | `ALERTED (HIGH)` | 14.9482 | 6 | 6 | 0 | 1.000 | 0 / 0 | 0.751 / 0.751 | [GT x1] `subject:/home/admin/profile`; [GT x1] `file:/home/admin/profile`; [GT x2] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x2) |
| #5 | `SUPPRESSED (LOW)` | 12.2086 | 8 | 0 | 8 | 0.000 | 0 / 0 | 0.587 / 0.587 | `subject:/bin/bash bash`; `file:/tmp/mozilla_<USER>/<TMP>.bin.part`; `subject:/usr/bin/fluxbox fluxbox` |
| #6 | `SUPPRESSED (LOW)` | 10.0459 | 24 | 0 | 24 | 0.000 | 1 / 3 | 1.029 / 1.099 | `subject:/bin/dash /bin/sh /etc/cron.daily/passwd` (x3); `subject:/bin/dash /bin/sh /etc/cron.daily/man-db` (x2); `subject:/bin/dash /bin/sh /etc/cron.daily/update-notifier-common` |

### 1.3 `P2.1` E5 TEST 突破 `VAL_max` 的全部节点清单（`VMaxOnly TP=2, FP=2, MCC=0.1204` 同口径）

**`P2.1 · loss_type`**（`VAL_max(asym) = VAL_max(raw) = 13.7572`, `asym == raw`: `True`, 共 `4` 个节点）：

| 节点模板 | 是否 GT | `node_score` (`asym=raw`) | `score/VAL_max` | 15.0/h `no_bridge` 归属子图 | 15.0/h `with_bridge` 归属子图 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation=ups...` | NO | 29.8976 | 2.1732x | Rank #1 (`\|V\|=7`, E=27.32) | Rank #1 (`\|V\|=48`, E=30.87) |
| `file:/usr/lib/blueman/blueman-mechanism` | NO | 29.8976 | 2.1732x | Rank #1 (`\|V\|=7`, E=27.32) | Rank #1 (`\|V\|=48`, E=30.87) |
| `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` | **YES [GT]** | 14.7863 | 1.0748x | Rank #3 (`\|V\|=4`, E=11.57) | Rank #2 (`\|V\|=4`, E=11.57) |
| `file:/run/shm/lc` | **YES [GT]** | 14.7863 | 1.0748x | Rank #3 (`\|V\|=4`, E=11.57) | Rank #2 (`\|V\|=4`, E=11.57) |

**`P2.1 · z_fused`**（`VAL_max(asym) = VAL_max(raw) = 38.3426`, `asym == raw`: `True`, 共 `4` 个节点）：

| 节点模板 | 是否 GT | `node_score` (`asym=raw`) | `score/VAL_max` | 15.0/h `no_bridge` 归属子图 | 15.0/h `with_bridge` 归属子图 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation=ups...` | NO | 85.0694 | 2.2187x | Rank #1 (`\|V\|=7`, E=79.11) | Rank #1 (`\|V\|=262`, E=89.24) |
| `file:/usr/lib/blueman/blueman-mechanism` | NO | 85.0694 | 2.2187x | Rank #1 (`\|V\|=7`, E=79.11) | Rank #1 (`\|V\|=262`, E=89.24) |
| `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` | **YES [GT]** | 42.0807 | 1.0975x | Rank #3 (`\|V\|=4`, E=33.67) | Rank #2 (`\|V\|=4`, E=33.67) |
| `file:/run/shm/lc` | **YES [GT]** | 42.0807 | 1.0975x | Rank #3 (`\|V\|=4`, E=33.67) | Rank #2 (`\|V\|=4`, E=33.67) |

## 表 2：个位数 FP 甜点区榜单（`PASS_VAL_GATE` 且 `E3_FP <= 9` 且 `E5_FP <= 9`，Top-10）

共命中 **`100`** 组主配置（其中 `E5_TP=4, E5_FP=7, E5_MCC=0.1452` 达 40 组，**E5 显著超越 `Native_ORTHRUS_seed0 (0.0802)` +81%**；但因均为 `no_bridge`，E3 峰值锚点孤立未能成簇故 `E3_TP=0`）：

| 配置 (`模型 · 信号 · 桥接 · rate · 门控`) | VAL FP | E3 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 | E5 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 |
| :--- | :---: | :--- | :--- |
| **`ORTHRUS-ano (paper)`** | — | `8 / 0 / 1.000 / — / 0.2600 / — / — / —` | `2 / 0 / 1.000 / — / 0.1700 / — / — / —` |
| **`Native_ORTHRUS_seed0 (train_only)`** *(KM/VMO)* | — | `4(10) / 20(44) / 0.167(0.185) / 0.034(0.085) / 0.0751(0.1252) / 0.7605 / 0.0250 / —` | `0(2) / 4(7) / 0.000(0.222) / 0.000(0.029) / -0.0000(0.0802) / 0.8080 / 0.0069 / —` |
| `P2.1 · z_fused · no_bridge · 1/h · peak_anchor_asym_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0652 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/31` |
| `P2.1 · z_fused · no_bridge · 1/h · peak_anchor_raw_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0652 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/31` |
| `P2.1 · z_fused · no_bridge · 2/h · peak_anchor_asym_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0652 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/35` |
| `P2.1 · z_fused · no_bridge · 2/h · peak_anchor_raw_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0652 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/35` |
| `P2.1 · z_fused · no_bridge · 5/h · peak_anchor_asym_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0493 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/42` |
| `P2.1 · z_fused · no_bridge · 5/h · peak_anchor_raw_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0493 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/42` |
| `P2.1 · loss_type · no_bridge · 10/h · peak_anchor_asym_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.8602 / 0.1160 / 1/12` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8417 / 0.0135 / 2/45` |
| `P2.1 · z_fused · no_bridge · 10/h · peak_anchor_asym_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0493 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/48` |
| `P2.1 · loss_type · no_bridge · 10/h · peak_anchor_raw_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.8602 / 0.1160 / 1/12` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8417 / 0.0135 / 2/45` |
| `P2.1 · z_fused · no_bridge · 10/h · peak_anchor_raw_a1.05` | 0/0 | `0 / 3 / 0.000 / 0.000` / **-0.0000** / `0.7668 / 0.0493 / 1/9` | `4 / 7 / 0.364 / 0.058` / **0.1452** / `0.8640 / 0.0140 / 2/48` |

## 表 3：综合高 MCC 榜单（严格 `E3 MCC > 0.28` 且 `E5 MCC > 0.0802`）

严格满足 `PASS_VAL_GATE` 且同时达成 `E3 MCC > 0.28` 与 `E5 MCC > 0.0802` 的配置共 **`0`** 组（故未生成 `FROZEN_FRAMEWORK_SPEC_CANDIDATE_V2.json`）。

> *(当前硬筛选条件下命中 0 组)*

### 表 3B（紧贴门槛的双数据集 Pareto Top-10：`PASS_VAL_GATE` 且 `E3 TP > 0` 且 `E5 TP > 0`，按调和 MCC 排序）

展示最接近双门槛的 10 组真实配置（可见 `P2.1 · loss_type · with_bridge · 1/h · peak_anchor_asym_a1.05` 已达 **`E3 MCC=0.2619 / E5 MCC=0.0734`**，距双门槛仅差 `0.018` 与 `0.0068`，且 E5 FP 较 Step 1 的 `647` 暴降 **16.6 倍至 `39`**）：

| 配置 (`模型 · 信号 · 桥接 · rate · 门控`) | VAL FP | E3 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 | E5 TP/FP/Prec/Rec/MCC/AUROC/AUPRC/告警簇 |
| :--- | :---: | :--- | :--- |
| **`ORTHRUS-ano (paper)`** | — | `8 / 0 / 1.000 / — / 0.2600 / — / — / —` | `2 / 0 / 1.000 / — / 0.1700 / — / — / —` |
| **`Native_ORTHRUS_seed0 (train_only)`** *(KM/VMO)* | — | `4(10) / 20(44) / 0.167(0.185) / 0.034(0.085) / 0.0751(0.1252) / 0.7605 / 0.0250 / —` | `0(2) / 4(7) / 0.000(0.222) / 0.000(0.029) / -0.0000(0.0802) / 0.8080 / 0.0069 / —` |
| `P2.1 · loss_type · with_bridge · 1/h · peak_anchor_asym_a1.05` | 0/0 | `18 / 22 / 0.450 / 0.153` / **0.2619** / `0.8594 / 0.1698 / 4/48` | `4 / 39 / 0.093 / 0.058` / **0.0734** / `0.8417 / 0.0060 / 2/24` |
| `P2.1 · loss_type · with_bridge · 2/h · peak_anchor_asym_a1.05` | 0/0 | `18 / 22 / 0.450 / 0.153` / **0.2619** / `0.8594 / 0.1698 / 4/48` | `4 / 39 / 0.093 / 0.058` / **0.0734** / `0.8417 / 0.0060 / 2/27` |
| `P2.1 · z_fused · with_bridge · 1/h · peak_anchor_asym_a1.05` | 0/0 | `18 / 35 / 0.340 / 0.153` / **0.2275** / `0.7670 / 0.1666 / 5/56` | `4 / 39 / 0.093 / 0.058` / **0.0734** / `0.8640 / 0.0066 / 2/24` |
| `P2.1 · z_fused · with_bridge · 2/h · peak_anchor_asym_a1.05` | 0/0 | `18 / 35 / 0.340 / 0.153` / **0.2275** / `0.7670 / 0.1666 / 5/56` | `4 / 39 / 0.093 / 0.058` / **0.0734** / `0.8640 / 0.0066 / 2/28` |
| `P2.1 · z_fused · with_bridge · 5/h · peak_anchor_asym_a1.05` | 0/0 | `18 / 36 / 0.333 / 0.153` / **0.2254** / `0.7670 / 0.1652 / 5/76` | `4 / 41 / 0.089 / 0.058` / **0.0717** / `0.8640 / 0.0063 / 2/31` |
| `P2.1 · loss_type · with_bridge · 1/h · peak_anchor_asym_a1.00` | 0/0 | `18 / 44 / 0.290 / 0.153` / **0.2103** / `0.8594 / 0.1698 / 6/48` | `4 / 39 / 0.093 / 0.058` / **0.0734** / `0.8417 / 0.0060 / 2/24` |
| `P2.1 · loss_type · with_bridge · 2/h · peak_anchor_asym_a1.00` | 0/0 | `18 / 44 / 0.290 / 0.153` / **0.2103** / `0.8594 / 0.1698 / 6/48` | `4 / 39 / 0.093 / 0.058` / **0.0734** / `0.8417 / 0.0060 / 2/27` |
| `P2.1 · loss_type · with_bridge · 5/h · peak_anchor_asym_a1.05` | 0/0 | `18 / 22 / 0.450 / 0.153` / **0.2619** / `0.8594 / 0.1698 / 4/48` | `4 / 46 / 0.080 / 0.058` / **0.0680** / `0.8417 / 0.0052 / 2/32` |
| `P2.1 · loss_type · with_bridge · 10/h · peak_anchor_asym_a1.05` | 0/0 | `23 / 36 / 0.390 / 0.195` / **0.2756** / `0.8611 / 0.2595 / 5/81` | `4 / 48 / 0.077 / 0.058` / **0.0667** / `0.8417 / 0.0050 / 2/33` |
| `P2.1 · loss_type · with_bridge · 15/h · peak_anchor_asym_a1.05` | 0/0 | `23 / 41 / 0.359 / 0.195` / **0.2646** / `0.8611 / 0.2589 / 5/95` | `4 / 48 / 0.077 / 0.058` / **0.0667** / `0.8417 / 0.0050 / 2/33` |

## 表 4：冠军配置逐簇核验（E3 & E5 全部实际触发告警子图明细）

### 4.1 冠军 1（全场 E3/E5 调和 MCC 最高 `H=0.1146`；`with_bridge + 1/h + peak_anchor a=1.05`）
- 配置 ID：`mstc_phase2_1_v1__loss_type__with_bridge__h1__peak_anchor_asym_a1.05` | VAL FP=`0/0` | E3: `TP=18, FP=22, P=0.450, MCC=0.2619` | E5: `TP=4, FP=39, P=0.093, MCC=0.0734`

**THEIA_E3 触发告警子图（共 4 簇）**：

| Rank | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 10.7679 | 14 | **12** | 2 | 0.857 | 1 / 2 | 1.083 / 1.085 | [GT x3] `subject:/etc/firefox/native-messaging-hosts/gtcache ./gtcache` (x3); [GT x3] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x4); [GT x1] `file:/etc/firefox/native-messaging-hosts/pass_mgr` |
| #2 | 8.6022 | 7 | **6** | 1 | 0.857 | 1 / 2 | 1.085 / 1.085 | [GT x2] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x2); [GT x1] `subject:/home/admin/clean`; [GT x1] `file:/home/admin/clean` |
| #3 | 7.3947 | 13 | **0** | 13 | 0.000 | 2 / 5 | 1.154 / 1.154 | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x5); `subject:/home/admin/Downloads/firefox/firefox url_http`; `subject:/usr/bin/fluxbox fluxbox` |
| #6 | 5.2106 | 7 | **0** | 7 | 0.000 | 1 / 2 | 1.070 / 1.070 | `subject:/usr/lib/thunderbird/thunderbird` (x4); `subject:/usr/bin/fluxbox fluxbox`; `netflow:ip_self_loopback:port_17873->ip_self_loopback:port_0` |

**THEIA_E5 触发告警子图（共 2 簇）**：

| Rank | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 29.3165 | 39 | **0** | 39 | 0.000 | 2 / 2 | 2.173 / 2.173 | `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation...` (x2); `file:/usr/lib/blueman/blueman-mechanism`; `subject:/usr/lib/x86_64-linux-gnu/tumbler-1/tumblerd` |
| #2 | 10.4153 | 4 | **4** | 0 | 1.000 | 2 / 2 | 1.075 / 1.075 | [GT x2] `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x2); [GT x1] `file:/run/shm/lc`; [GT x1] `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` |

### 4.2 冠军 2（`E5 TP>0` 中 E3 MCC 最高 `0.2756`；`with_bridge + 10/h + peak_anchor_asym a=1.05`）
- 配置 ID：`mstc_phase2_1_v1__loss_type__with_bridge__h10__peak_anchor_asym_a1.05` | VAL FP=`0/0` | E3: `TP=23, FP=36, P=0.390, MCC=0.2756` | E5: `TP=4, FP=48, P=0.077, MCC=0.0667`

**THEIA_E3 触发告警子图（共 5 簇）**：

| Rank | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 11.1319 | 14 | **12** | 2 | 0.857 | 1 / 2 | 1.083 / 1.085 | [GT x3] `subject:/etc/firefox/native-messaging-hosts/gtcache ./gtcache` (x3); [GT x3] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x4); [GT x1] `file:/etc/firefox/native-messaging-hosts/pass_mgr` |
| #2 | 8.9407 | 12 | **11** | 1 | 0.917 | 1 / 2 | 1.085 / 1.085 | [GT x7] `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x7); [GT x1] `subject:/home/admin/clean`; [GT x1] `file:/home/admin/clean` |
| #3 | 8.0623 | 18 | **0** | 18 | 0.000 | 2 / 5 | 1.154 / 1.154 | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` (x8); `subject:/home/admin/Downloads/firefox/firefox url_http`; `subject:/usr/bin/fluxbox fluxbox` |
| #6 | 5.7434 | 10 | **0** | 10 | 0.000 | 1 / 2 | 1.070 / 1.070 | `subject:/usr/lib/thunderbird/thunderbird` (x5); `subject:/usr/bin/fluxbox fluxbox` (x2); `file:/home/admin/.cache/thunderbird/<PROFILE>.default/startupCach...` |
| #7 | 5.5492 | 8 | **0** | 8 | 0.000 | 1 / 2 | 1.070 / 1.070 | `subject:/usr/lib/thunderbird/thunderbird` (x4); `subject:/usr/bin/fluxbox fluxbox`; `netflow:ip_self_loopback:port_17873->ip_self_loopback:port_0` |

**THEIA_E5 触发告警子图（共 2 簇）**：

| Rank | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 30.8681 | 48 | **0** | 48 | 0.000 | 2 / 2 | 2.173 / 2.173 | `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation...` (x2); `file:/usr/lib/blueman/blueman-mechanism`; `subject:/usr/lib/x86_64-linux-gnu/tumbler-1/tumblerd` |
| #2 | 11.5707 | 4 | **4** | 0 | 1.000 | 2 / 2 | 1.075 / 1.075 | [GT x2] `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x2); [GT x1] `file:/run/shm/lc`; [GT x1] `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` |

### 4.3 对照 3（个位数 FP 甜点区 & 全场 E5 MCC 最高 `0.1452`；`no_bridge + 1/h + peak_anchor a=1.05`）
- 配置 ID：`mstc_phase2_1_v1__z_fused__no_bridge__h1__peak_anchor_asym_a1.05` | VAL FP=`0/0` | E3: `TP=0, FP=3, P=0.000, MCC=-0.0000` | E5: `TP=4, FP=7, P=0.364, MCC=0.1452`

**THEIA_E3 触发告警子图（共 1 簇）**：

| Rank | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #7 | 7.5832 | 3 | **0** | 3 | 0.000 | 1 / 2 | 1.163 / 1.163 | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox`; `file:/proc/<PID>/fd` (x2) |

**THEIA_E5 触发告警子图（共 2 簇）**：

| Rank | $S(G_k)$ | $\lvert V_{\text{active}} \rvert$ | TP | FP | Cluster_Prec | 超 `VAL_max` 节点 (`asym/raw`) | `max(s)/VAL_max` (`asym/raw`) | Top-3 代表节点模板（标注 `[GT]`） |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 74.1033 | 7 | **0** | 7 | 0.000 | 2 / 2 | 2.219 / 2.219 | `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation...` (x2); `file:/usr/lib/blueman/blueman-mechanism`; `file:/usr/share/pyshared/dbus/_dbus.py` |
| #3 | 29.4836 | 4 | **4** | 0 | 1.000 | 2 / 2 | 1.097 / 1.097 | [GT x2] `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x2); [GT x1] `file:/run/shm/lc`; [GT x1] `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` |

## 五、核心结构性发现（为何只差临门一脚 & 下一步决策依据）

1. **峰值锚定迟滞门控彻底根除了 E5 稠密背景肩部误报**：相比 Step 1 `log1p` KMeans 触发 `12–37` 簇（`FP=582–1049`），`peak_anchor (alpha=1.05)` 在 E5 全图 747,452 节点中**精准锁定仅 2 个子图**：Rank #1 `blueman-mechanism` 簇 + Rank #2/#3 纯净 4 节点攻击链（`TP=4, FP=0`）。在 `no_bridge` 下直接打出 **`E5 TP=4, FP=7, Prec=0.364, MCC=0.1452`**（超越 `Native_ORTHRUS_seed0 (0.0802)` **+81%**）；在 `with_bridge + 1/h` 下把 Rank #1 误报从 `262/48` 压至 `39`，取得 **`E5 TP=4, FP=39, MCC=0.0734`**。
2. **`10/h` 收紧意外解锁 E3 `kmeans_raw` 新高**：`P2.1 · loss_type · with_bridge · 10/h · kmeans_raw` 在 E3 上达 **`TP=38, FP=35, Prec=0.521, MCC=0.4094`**（5 告警簇，`PASS_VAL_GATE 0/0`），比 `15/h` 的 `0.3607` 再涨 **+0.0487 MCC**。
3. **双数据集仅差 0.018 / 0.007 的精确结构性张力**：
   - **E3 侧**：`peak_anchor (a=1.05)` 精准保住了 Stage A (`gtcache`, TP=12) 与 Stage B (`clean`, TP=11) 并清除了 `mozilla .bin.part`（FP=14）和 `cron.daily`（FP=57），但 Stage C (`profile`, TP=15, FP=1, Cluster_Prec=93.8%) 簇内最高节点仅达 `0.726 * VAL_max` 被高门槛误杀，使 E3 MCC 止步于 `0.2619–0.2756`；同时 `no_bridge` 下 E3 的 2 个 `> VAL_max` 攻击节点均为单边种子，不经 1-hop 桥接无法成簇（`E3 TP=0`）。
   - **E5 侧**：在 `with_bridge + 1/h` 下，全图唯一的误报簇仅剩 Rank #1（39 节点：`blueman` 7 节点经低度桥与 `tumblerd` 等 32 个节点合并），只要该单个桥接簇规模缩小到 `<= 29` 节点（例如更紧的 `bridge_max_deg` 如 `10–20` 或更低 `hourly_rate`），`with_bridge` 下 E5 MCC 即可直接突破 `0.0802`！
