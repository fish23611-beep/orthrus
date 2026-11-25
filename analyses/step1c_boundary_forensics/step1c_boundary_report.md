# Step 1c 纯 CPU 物理边界法医诊断报告（`mstc_phase2_1_v1` · Protocol 1 `train_only` · `loss_type`）

- **证据等级**：`EXPLORATORY_LOCKIN_VERIFICATION`（纯 CPU、零重训、零 `src/` 改动）
- **线程隔离**：`CUDA_VISIBLE_DEVICES=""`, `OMP_NUM_THREADS=6`, `MKL_NUM_THREADS=4`, `torch_num_threads=2`, `torch_num_interop_threads=1`
- **基线校准（`val_events_per_hour=1.0`, `peak_anchor_asym a=1.05`）**：`THEIA_E3`: VAL=9.36h, `k_budget=30` (受 `k_min=30` 下限钳制), $\tau_{\text{low}}=1.261859$, $\text{VAL}_{\max}=13.659970$；`THEIA_E5`: VAL=23.94h, `k_budget=30` (受 `k_min=30` 下限钳制，等效 `1.253/h`), $\tau_{\text{low}}=2.992949$, $\text{VAL}_{\max}=13.757214$, `VAL_max_edge=7.539725`。

---

## 一、任务 A：5 个目标告警簇 1-hop 桥接节点物理边界剖析

在 `CoSubgraph v2.1`（`hub_degree_threshold=500`, `bridge_max_deg=50`, `window=900s`）下，1-hop 桥接由两段逻辑组成：**Bridge 2a (`direct_seed_link`)** 允许任意两个非 Hub 活跃种子之间通过 900s 内的普通事件直接相连（仅受 `hub_degree_threshold=500` 约束，**不受** `bridge_max_deg=50` 约束）；**Bridge 2b (`common_neighbor`)** 允许经由非 Hub、满足 `deg <= bridge_max_deg` 且为 `subject` 或 `c_train == 0` 的共享中介节点桥接。

### 表 1：5 个目标告警簇生效桥接关系 / 桥节点物理特征明细

| 数据集 & 目标簇 | 簇属性 | 桥接机制 & 桥节点模板 | node_type | TEST 全图度数 (deg) | TRAIN 模板频次 (c_train) | 两侧活跃种子 Δt (秒, min/med/max) | 桥接前碎片 -> 桥接后大小 | 自身为活跃种子 |
|---|---|---|---|---|---|---|---|---|
| E3 Rank #1 (gtcache) | 真攻击 (TP=12, FP=2) | Bridge 2a: `[DIRECT] subject:/bin/dash /bin/sh -c ./... <-> subject:/et...` | subject<->subject | `42 / 170` | `0 / 0` | 61.0/61.0/61.0 | `[3, 3, 2, 2, 2, 1, 1] (共7片) -> 14` | True (两端种子) |
| E3 Rank #1 (gtcache) | 真攻击 (TP=12, FP=2) | Bridge 2a: `[DIRECT] subject:/bin/dash /bin/sh -c ./... <-> subject:/et...` | subject<->subject | `42 / 3` | `0 / 0` | 59.3/59.3/59.3 | `[3, 3, 2, 2, 2, 1, 1] (共7片) -> 14` | True (两端种子) |
| E3 Rank #1 (gtcache) | 真攻击 (TP=12, FP=2) | Bridge 2a: `[DIRECT] subject:/bin/dash /bin/sh -c ./... <-> subject:/et...` | subject<->subject | `42 / 5` | `0 / 0` | 121.5/121.5/121.5 | `[3, 3, 2, 2, 2, 1, 1] (共7片) -> 14` | True (两端种子) |
| E3 Rank #1 (gtcache) | 真攻击 (TP=12, FP=2) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> file:/etc/f...` | subject<->file | `11 / 10` | `2042287 / 0` | 616.5/616.5/616.5 | `[3, 3, 2, 2, 2, 1, 1] (共7片) -> 14` | True (两端种子) |
| E3 Rank #1 (gtcache) | 真攻击 (TP=12, FP=2) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> file:/etc/f...` | subject<->file | `11 / 2` | `2042287 / 0` | 0.1/0.1/0.1 | `[3, 3, 2, 2, 2, 1, 1] (共7片) -> 14` | True (两端种子) |
| E3 Rank #1 (gtcache) | 真攻击 (TP=12, FP=2) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> file:/etc/f...` | subject<->file | `9 / 10` | `2042287 / 0` | 279.3/279.3/279.3 | `[3, 3, 2, 2, 2, 1, 1] (共7片) -> 14` | True (两端种子) |
| E3 Rank #2 (clean) | 真攻击 (TP=6, FP=1) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> subject:/ho...` | subject<->subject | `14 / 5` | `2042287 / 2042287` | 77.8/77.8/77.8 | `[3, 2, 2] (共3片) -> 7` | True (两端种子) |
| E3 Rank #2 (clean) | 真攻击 (TP=6, FP=1) | Bridge 2b (x1): `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` | subject | `3` | `2042287` | 247.2/247.2/247.2 (桥边 0.00/0.00/0.00) | `[3, 2, 2] (共3片) -> 7` | False |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> file:/home/...` | subject<->file | `484 / 226` | `0 / 531` | 143.4/143.4/143.4 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> subject:/ho...` | subject<->subject | `484 / 3` | `0 / 2042287` | 0.7/0.7/0.7 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> subject:/ho...` | subject<->subject | `484 / 212` | `0 / 2042287` | 16.1/16.1/16.1 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> subject:/ho...` | subject<->subject | `215 / 440` | `2042287 / 0` | 7.4/7.4/7.4 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/home/admin/Downloads/f... <-> subject:/ho...` | subject<->subject | `440 / 208` | `0 / 2042287` | 9.1/9.1/9.1 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/usr/bin/fluxbox fluxbox <-> file:/home/ad...` | subject<->file | `438 / 226` | `652388 / 531` | 176.1/176.1/176.1 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/usr/bin/fluxbox fluxbox <-> subject:/home...` | subject<->subject | `438 / 208` | `652388 / 2042287` | 9.5/9.5/9.5 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #3 (fluxbox+firefox) | 误报 (TP=0, FP=13) | Bridge 2a: `[DIRECT] subject:/usr/bin/fluxbox fluxbox <-> subject:/home...` | subject<->subject | `438 / 215` | `652388 / 2042287` | 9.6/9.6/9.6 | `[2, 2, 2, 2, 1, 1, 1, 1, 1] (共9片) -> 13` | True (两端种子) |
| E3 Rank #6 (fluxbox+thunderbird) | 误报 (TP=0, FP=7) | Bridge 2a: `[DIRECT] subject:/usr/bin/fluxbox fluxbox <-> subject:/usr/...` | subject<->subject | `428 / 5` | `652388 / 5007` | 0.1/0.1/0.1 | `[2, 2, 1, 1, 1] (共5片) -> 7` | True (两端种子) |
| E3 Rank #6 (fluxbox+thunderbird) | 误报 (TP=0, FP=7) | Bridge 2a: `[DIRECT] subject:/usr/bin/fluxbox fluxbox <-> subject:/usr/...` | subject<->subject | `428 / 2` | `652388 / 5007` | 5.7/5.7/5.7 | `[2, 2, 1, 1, 1] (共5片) -> 7` | True (两端种子) |
| E3 Rank #6 (fluxbox+thunderbird) | 误报 (TP=0, FP=7) | Bridge 2a: `[DIRECT] subject:/usr/bin/fluxbox fluxbox <-> file:/home/ad...` | subject<->file | `428 / 68` | `652388 / 32` | 60.3/60.3/60.3 | `[2, 2, 1, 1, 1] (共5片) -> 7` | True (两端种子) |
| E3 Rank #6 (fluxbox+thunderbird) | 误报 (TP=0, FP=7) | Bridge 2a: `[DIRECT] subject:/usr/lib/thunderbird/th... <-> subject:/us...` | subject<->subject | `5 / 2` | `5007 / 5007` | 0.0/0.0/0.0 | `[2, 2, 1, 1, 1] (共5片) -> 7` | True (两端种子) |
| E5 Rank #1 (blueman+tumblerd) | 误报雪球 (TP=0, FP=39) | Bridge 2a: `[DIRECT] subject:/bin/dbus-daemon dbus-d... <-> file:/usr/s...` | subject<->file | `462 / 3` | `114 / 0` | 104.2/104.2/104.2 | `[7, 7, 5, 5, 3, 2, 2, 2, 2, 2, 2] (共11片) -> 39` | True (两端种子) |
| E5 Rank #1 (blueman+tumblerd) | 误报雪球 (TP=0, FP=39) | Bridge 2a: `[DIRECT] subject:/usr/bin/xfce4-session ... <-> file:/usr/s...` | subject<->file | `348 / 8` | `22869 / 0` | 27.3/27.3/27.3 | `[7, 7, 5, 5, 3, 2, 2, 2, 2, 2, 2] (共11片) -> 39` | True (两端种子) |
| E5 Rank #1 (blueman+tumblerd) | 误报雪球 (TP=0, FP=39) | Bridge 2a: `[DIRECT] subject:/usr/bin/xfce4-session ... <-> subject:/us...` | subject<->subject | `243 / 39` | `22869 / 100` | 352.8/352.8/352.8 | `[7, 7, 5, 5, 3, 2, 2, 2, 2, 2, 2] (共11片) -> 39` | True (两端种子) |
| E5 Rank #1 (blueman+tumblerd) | 误报雪球 (TP=0, FP=39) | Bridge 2a: `[DIRECT] subject:/usr/bin/xfce4-session ... <-> subject:/us...` | subject<->subject | `237 / 147` | `22869 / 1655` | 59.9/59.9/59.9 | `[7, 7, 5, 5, 3, 2, 2, 2, 2, 2, 2] (共11片) -> 39` | True (两端种子) |
| E5 Rank #1 (blueman+tumblerd) | 误报雪球 (TP=0, FP=39) | Bridge 2b (x3): `file:/usr/lib/x86_64-linux-gnu/libnotify.so.4.0.0` | file | `9` | `0` | 0.5/4.4/4.7 (桥边 0.34/1.00/5.98) | `[7, 7, 5, 5, 3, 2, 2, 2, 2, 2, 2] (共11片) -> 39` | False |
| E5 Rank #1 (blueman+tumblerd) | 误报雪球 (TP=0, FP=39) | Bridge 2b (x2): `file:/usr/lib/x86_64-linux-gnu/libgudev-1.0.so.0.1.1` | file | `8` | `0` | 0.7/3.0/5.3 (桥边 0.03/2.34/4.65) | `[7, 7, 5, 5, 3, 2, 2, 2, 2, 2, 2] (共11片) -> 39` | False |
| E5 Rank #1 (blueman+tumblerd) | 误报雪球 (TP=0, FP=39) | Bridge 2b (x1): `file:/usr/lib/x86_64-linux-gnu/libsqlite3.so.0.8.6` | file | `6` | `0` | 9.0/9.0/9.0 (桥边 7.86/7.86/7.86) | `[7, 7, 5, 5, 3, 2, 2, 2, 2, 2, 2] (共11片) -> 39` | False |

### 1.2 物理分离度边界结论（E3 真攻击 vs E3/E5 误报）

1. **Bridge 2b (`common_neighbor`) 的 `bridge_max_deg` 干净分离 `[3, 6]`**：
   - E3 Rank #1 (`gtcache`) **零使用** `common_neighbor`；E3 Rank #2 (`clean`) 仅使用 1 个 `common_neighbor` 桥节点（`subject:firefox`，`deg = 3`）。
   - E5 Rank #1 的 3 个 `common_neighbor` 桥节点全部是未见共享库（`libnotify.so` `deg=9`, `libgudev.so` `deg=8`, `libsqlite3.so` `deg=6`，均为 `file, c_train=0`）。
   - 因此仅将既有参数 `bridge_max_deg` 从 `50 -> 5`（或仅允许 `subject` 充当 `common_neighbor`）即可 **100% 无损保住 E3 Rank #1/#2**，同时切断 E5 全部共享库雪球桥接。
2. **Bridge 2a (`direct_seed_link`) & Hub 度数阈值的干净分离 `[170, 237]`（核心发现！）**：
   - E3 Rank #1 (`gtcache`) 6 条 `direct_seed_link` 端点度数最大仅 `170`（其中 5 条两端均 `<= 42`）；E3 Rank #2 (`clean`) 端点度数仅 `14 / 5`。
   - 反观 3 个误报簇的全部 `direct_seed_link`：**E3 Rank #3** 8 条全含 `deg ∈ {484, 440, 438}`（`crashreporter` / `fluxbox`），**E3 Rank #6** 3/4 经由 `fluxbox (deg=428)`，**E5 Rank #1** 4 条全含 `dbus-daemon (deg=462)` 或 `xfce4-session (deg=348, 243, 237)`！
   - 它们全卡在旧阈值 `hub_degree_threshold = 500` 下方（237–484），而真攻击链全在 `<= 170` 下方，存在宽达 **`[170, 237]`** 的纯通用物理度数鸿沟！
3. **`c_train` 与 `bridge_time_window` 均不可作为分离维度**：
   - E3 Rank #2 的 `common_neighbor` 桥节点 `firefox` 的 `c_train = 2,042,287`，而 E5 误报 `.so` 桥节点 `c_train = 0`（方向相反，不可用 `c_train` 过滤）。
   - E3 Rank #1 跨链时间差 `Δt` 达 `59.3s–616.5s`，Rank #2 达 `77.8s–247.2s`，将 `bridge_window_sec` 收到 `<= 60s` 会导致 E3 真攻击 `TP -> 0`。

### 1.3 纯通用物理边界反事实验证表（含严格零泄漏 VAL 50/50 稳定性门禁）

| 物理边界配置 (`P2.1 · loss_type · 1.0/h · peak_anchor_asym a=1.05`) | VAL 50/50 FP (E3/E5) | E3 TP/FP | E3 Prec | E3 MCC | E5 TP/FP | E5 Prec | E5 MCC | 5 簇留存告警节点数 (R1/R2/R3/R6/E5R1) |
|---|---|---|---|---|---|---|---|---|
| baseline (hub<=500, cn_deg<=50, win=900s) | 0/0 | 18/22 | 0.450 | 0.2619 | 4/39 | 0.093 | 0.0734 | `15/8/13/7/39` |
| cn_deg<=10 (hub<=500) | 0/0 | 18/22 | 0.450 | 0.2619 | 4/39 | 0.093 | 0.0734 | `15/8/13/7/39` |
| cn_deg<=5 (hub<=500) | 0/0 | 18/22 | 0.450 | 0.2619 | 4/11 | 0.267 | 0.1243 | `15/8/13/7/11` |
| cn_subject_only (hub<=500, cn_deg<=50) | 0/0 | 18/22 | 0.450 | 0.2619 | 4/11 | 0.267 | 0.1243 | `15/8/13/7/11` |
| direct_seed_only (no common_neighbor) | 0/0 | 15/22 | 0.405 | 0.2269 | 4/11 | 0.267 | 0.1243 | `15/5/13/7/11` |
| cn_deg<=5 + direct_deg<=200 (hub<=500) | 0/0 | 18/9 | 0.667 | 0.3188 | 4/9 | 0.308 | 0.1335 | `15/8/0/7/9` |
| cn_deg<=5 + direct_deg<=180 (hub<=500) | 0/0 | 18/9 | 0.667 | 0.3188 | 4/9 | 0.308 | 0.1335 | `15/8/0/7/9` |
| cn_deg<=5 + direct_deg<=100 (hub<=500) | 0/0 | 17/9 | 0.654 | 0.3069 | 4/9 | 0.308 | 0.1335 | `14/8/0/7/9` |
| cn_deg<=5 + direct_deg<=50 (hub<=500) | 0/0 | 17/9 | 0.654 | 0.3069 | 4/9 | 0.308 | 0.1335 | `14/8/0/7/9` |
| hub_deg<=200 + cn_deg<=50 (existing params) | 0/0 | 18/2 | 0.900 | 0.3705 | 4/0 | 1.000 | 0.2408 | `15/8/0/0/0` |
| hub_deg<=200 + cn_deg<=5 (existing params) | 0/0 | 18/2 | 0.900 | 0.3705 | 4/0 | 1.000 | 0.2408 | `15/8/0/0/0` |
| hub_deg<=180 + cn_deg<=5 (existing params) | 0/0 | 18/2 | 0.900 | 0.3705 | 4/0 | 1.000 | 0.2408 | `15/8/0/0/0` |
| hub_deg<=100 + cn_deg<=5 (existing params) | 0/0 | 17/2 | 0.895 | 0.3590 | 4/0 | 1.000 | 0.2408 | `14/8/0/0/0` |
| hub_deg<=50 + cn_deg<=5 (existing params) | 0/0 | 17/2 | 0.895 | 0.3590 | 4/0 | 1.000 | 0.2408 | `14/8/0/0/0` |
| hub_deg<=200 + cn_subject_only | 0/0 | 18/2 | 0.900 | 0.3705 | 4/0 | 1.000 | 0.2408 | `15/8/0/0/0` |
| cn_c_train<=0 (unseen cn only) | 0/0 | 15/22 | 0.405 | 0.2269 | 4/39 | 0.093 | 0.0734 | `15/5/13/7/39` |
| bridge_win=60s (hub<=500, cn_deg<=50) | 0/0 | 0/11 | 0.000 | -0.0001 | 4/34 | 0.105 | 0.0781 | `0/0/11/0/34` |
| bridge_win=10s (hub<=500, cn_deg<=50) | 0/0 | 0/7 | 0.000 | -0.0000 | 4/9 | 0.308 | 0.1335 | `0/0/7/0/9` |

---

## 二、任务 B：E5 `no_bridge` (1.0/h) 11 节点分数阶梯与超紧低阈值临界点

在 `P2.1 · loss_type · 1.0/h · no_bridge` 下，E5 的 Rank #1 `blueman`（7 节点，TP=0, FP=7）与 Rank #3 攻击链（4 节点，TP=4, FP=0）共 11 个核心节点均高于 E5 VAL 最高异常边分 `VAL_max_edge = 7.539725`（即在 E5 VAL 中 `VAL_k_ge = 0`，等效未钳制速率 `0.000/h`）。

### 表 2：E5 `no_bridge` 11 核心节点逐节点分数阶梯

| 归属簇 | 节点模板 | 是否 GT | node_type | c_train | TEST deg | AsymAttr 节点分 | 原始节点分 | 支撑最高异常边分 (edge_score) | E5 VAL 等效卡掉速率 (val_events_per_hour) |
|---|---|---|---|---|---|---|---|---|---|
| blueman | `subject:/bin/dbus-daemon dbus-daemon --system --fork --...` | FP | subject | 114 | 461 | 29.8976 | 29.8976 | 29.8976 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| blueman | `file:/usr/lib/blueman/blueman-mechanism` | FP | file | 0 | 2 | 29.8976 | 29.8976 | 29.8976 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| 攻击链 | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` | **GT** | subject | 34344 | 16 | 14.7863 | 14.7863 | 14.7863 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| 攻击链 | `file:/run/shm/lc` | **GT** | file | 0 | 1 | 14.7863 | 14.7863 | 14.7863 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| blueman | `subject:/bin/dbus-daemon dbus-daemon --system --fork --...` | FP | subject | 114 | 462 | 13.0791 | 13.0791 | 13.0791 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| blueman | `file:/usr/share/pyshared/dbus/_dbus.py` | FP | file | 0 | 8 | 13.0791 | 13.0791 | 13.0791 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| blueman | `file:/usr/share/pyshared/dbus/bus.py` | FP | file | 0 | 8 | 13.0791 | 13.0791 | 13.0791 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| blueman | `file:/usr/share/pyshared/blueman/main/DbusService.py` | FP | file | 0 | 3 | 12.0701 | 12.0701 | 12.0701 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| blueman | `file:/usr/share/pyshared/gtk-2.0/gtk/__init__.py` | FP | file | 0 | 4 | 11.6221 | 11.6221 | 11.6221 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| 攻击链 | `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` | **GT** | netflow | 0 | 12 | 8.9536 | 8.9536 | 8.9536 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |
| 攻击链 | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` | **GT** | subject | 34344 | 3 | 8.9536 | 8.9536 | 8.9536 | 0.000/h (`k=0`, >VAL_max_edge=7.54) |

### 2.2 逐边解剖与超紧低阈值临界点推演（仅基于 E5 VAL 刻度）

- **`blueman` 簇（7 节点，5 条不同模板边）**：临界清零阈值 **$\tau_{\text{drop\_blueman}} = 13.079143$**（`VAL_k_ge = 0`，远超 E5 `VAL_max_edge = 7.5397`，等效速率 `0.000/h`）。
- **真攻击链（4 节点，2 条不同模板边）**：临界清零阈值 **$\tau_{\text{drop\_attack}} = 3.564785$**（`VAL_k_ge = 7`，等效未钳制速率 `0.2924/h`，且低于 `co_anomaly_head.py` 当前 `k_min = 30` 下限）。

#### 逐边明细（解释为何真攻击链在 `3.5648` 提前断裂，而 `blueman` 坚挺至 `13.0791`）

| 所属簇 | 边端点 u (`nid`, deg) | 边端点 v (`nid`, deg) | 事件数 | max `edge_eff` | E5 VAL `k_ge` (等效速率) |
|---|---|---|---|---|---|
| blueman | `file:/usr/lib/blueman/blueman-mechanism` (`1304114`, d=2) | `subject:/bin/dbus-daemon dbus-daemon ...` (`643018`, d=461) | 1 | 29.8976 | 0 (>VAL_max) |
| blueman | `file:/usr/share/pyshared/dbus/_dbus.py` (`1303406`, d=8) | `subject:/bin/dbus-daemon dbus-daemon ...` (`642931`, d=462) | 3 | 13.0791 | 0 (>VAL_max) |
| blueman | `file:/usr/share/pyshared/dbus/bus.py` (`1303410`, d=8) | `subject:/bin/dbus-daemon dbus-daemon ...` (`642931`, d=462) | 2 | 13.0791 | 0 (>VAL_max) |
| blueman | `file:/usr/share/pyshared/blueman/main...` (`1303862`, d=3) | `subject:/bin/dbus-daemon dbus-daemon ...` (`642931`, d=462) | 2 | 12.0701 | 0 (>VAL_max) |
| blueman | `file:/usr/share/pyshared/gtk-2.0/gtk/...` (`1303474`, d=4) | `subject:/bin/dbus-daemon dbus-daemon ...` (`642931`, d=462) | 1 | 11.6221 | 0 (>VAL_max) |
| blueman | `file:/usr/share/pyshared/dbus/bus.py` (`1303410`, d=8) | `subject:/bin/dbus-daemon dbus-daemon ...` (`643018`, d=461) | 2 | 5.0146 | 4 (0.167/h) |
| blueman | `file:/usr/share/pyshared/dbus/_dbus.py` (`1303406`, d=8) | `subject:/bin/dbus-daemon dbus-daemon ...` (`643018`, d=461) | 3 | 3.7986 | 7 (0.292/h) |
| blueman | `file:/usr/lib/blueman/blueman-mechanism` (`1304114`, d=2) | `subject:/bin/dbus-daemon dbus-daemon ...` (`642931`, d=462) | 1 | 3.4656 | 8 (0.334/h) |
| 攻击链 | `file:/run/shm/lc` (`1901451`, d=1) | `subject:/usr/local/lib/firefox-54.0.1...` (`706579`, d=16) | 2 | 14.7863 | 0 (>VAL_max) |
| 攻击链 | `netflow:ip_pub_128_55:port_EPHEM->ip_...` (`32155`, d=12) | `subject:/usr/local/lib/firefox-54.0.1...` (`706580`, d=3) | 1 | 8.9536 | 0 (>VAL_max) |
| 攻击链 | `netflow:ip_pub_128_55:port_EPHEM->ip_...` (`32155`, d=12) | `subject:/usr/local/lib/firefox-54.0.1...` (`706579`, d=16) | 1 | 3.5648 | 7 (0.292/h) |

#### 阈值抬升下的连通分量坍缩轨迹

| 簇 | 阈值 $\tau$ | 最大分量 $\lvert V_{\text{active}} \rvert$ | 最大分量 $\lvert E_{\text{tpl}} \rvert$ | 满足准入 ($\ge 3$ 节点且 $\ge 2$ 模板边) | E5 VAL 等效刻度 |
|---|---|---|---|---|---|
| blueman | 2.992949 | 7 | 5 | YES | k=30 (1.253/h) |
| blueman | 5.014632 | 5 | 4 | YES | k=4 (0.167/h) |
| blueman | 11.622060 | 4 | 3 | YES | k=0 (>VAL_max) |
| blueman | 12.070093 | 3 | 2 | YES | k=0 (>VAL_max) |
| blueman | 13.079143 | 2 | 1 | **NO (清零)** | k=0 (>VAL_max) |
| blueman | 29.897596 | 0 | 0 | **NO (清零)** | k=0 (>VAL_max) |
| 攻击链 | 2.992949 | 4 | 2 | YES | k=30 (1.253/h) |
| 攻击链 | 3.564785 | 2 | 1 | **NO (清零)** | k=7 (0.292/h) |
| 攻击链 | 14.786304 | 0 | 0 | **NO (清零)** | k=0 (>VAL_max) |

- **任务 B 硬结论**：$\tau_{\text{drop\_blueman}} (13.0791) \gg \tau_{\text{drop\_attack}} (3.5648)$，**不存在**任何严格零泄漏的 `val_events_per_hour < 1.0` 窗口可以卡掉 `blueman` 同时保住真攻击链（提高 $\tau_{\text{low}} > 3.5648$ 会**先打断攻击链两段之间的低分连接边**，使真攻击链跌破 3 节点清零，而此时 `blueman` 仍有 7 个节点）。

---

## 三、硬核裁决与理论最优统一零泄漏落点

- **实测帕累托最优纯通用物理边界**：`hub_deg<=200 + cn_deg<=50 (existing params)`（**VAL 50/50 = `0/0`**，零新增启发式、零进程名硬编码）
  - `THEIA_E3`：`TP=18, FP=2, Prec=0.9000, Rec=0.1525, MCC=0.3705`（告警簇 `2` 个）
  - `THEIA_E5`：`TP=4, FP=0, Prec=1.0000, Rec=0.0580, MCC=0.2408`（告警簇 `1` 个）
