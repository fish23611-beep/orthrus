# 第一步：纯 CPU、零重训 E5 救回与最终锁版验证报告（`EXPLORATORY_LOCKIN_VERIFICATION`）

> **工程与防泄漏核查声明**：
> - **纯 CPU、零重训**：全程设置 `CUDA_VISIBLE_DEVICES=""`，严格注入 `OMP_NUM_THREADS=6 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE` 与 `torch.set_num_threads(2)` / `torch.set_num_interop_threads(1)`，直接读取冻结 Protocol 1 (`train_only`) `.npz` 缓存，总耗时 **`123.82s`**。
> - **只读保护区与清单校验**：已核实 `/mnt/datadisk/yby/mstc/artifacts/{nta_runtime_v3_2_p0_seed0,mstc_phase2_1_v1,mstc_phase2_2_v1,mstc_phase2_v1,mstc_paper_dual_protocol_v1}/` 中全部 13 份 `frozen_val_manifest.json` 及 `nta_runtime_v3_2_p0_seed0` 的 2 份 `frozen_evaluation.json` 均满足 **`test_read: false`**；未修改 `/tmp/orthrus-nta-p0-20261120` 或任何受保护目录，也未覆盖既有 `FROZEN_FRAMEWORK_SPEC.json`。
> - **单元测试验证**：在 `CoAnomalyDetector v2.1` 新增向后兼容参数 `kmeans_energy_transform: Literal["raw", "log1p"] = "raw"` 后，原有 **24/24** 与新增单测合计 **25/25 全部通过**。
> - **零数据集定制**：全部 16 组配置使用完全同一套参数同时运行 `THEIA_E3`（118 GT 节点）与 `THEIA_E5`（69 GT 节点），阈值预算严格仅在正常 VAL 上校准（`hourly_rate = 15.0/h`）。

---

## 一、核心裁决与关键问题直答

### 1. 锁版门禁总裁决：**未出现同时满足「E3 MCC > 0.30 且 E5 MCC > 0.0802」的纯后处理配置（`NO-GO` 待人工裁决）**

- **第一道硬门禁（正常 VAL 50/50 时序留出）**：全部 **16/16** 组配置均满足 `E3_VAL_FP == 0` 且 `E5_VAL_FP == 0`（`Subgraph_VMax+KM` 与 `Subgraph_VMaxOnly` 均为 `0/0`），全部标记 **`PASS_VAL_GATE`**。
- **第二道核心指标门禁**：
  - 满足 `E3 MCC > 0.30` 的配置共 **4 组**（全部采用 `with_bridge`）：
    - `mstc_phase2_2_v1__z_fused__with_bridge__log1p`：E3 `TP=24, FP=27, MCC=0.3093` | E5 `TP=3, FP=926, MCC=0.0115`（告警子图 `13/25`）
    - `mstc_phase2_1_v1__loss_type__with_bridge__raw`：E3 `TP=38, FP=56, MCC=0.3607` | E5 `TP=0, FP=48, MCC=-0.0001`（告警子图 `1/27`）
    - `mstc_phase2_2_v1__loss_type__with_bridge__raw`：E3 `TP=26, FP=35, MCC=0.3064` | E5 `TP=0, FP=848, MCC=-0.0003`（告警子图 `10/28`）
    - `mstc_phase2_2_v1__z_fused__with_bridge__raw`：E3 `TP=24, FP=19, MCC=0.3369` | E5 `TP=0, FP=905, MCC=-0.0003`（告警子图 `9/25`）
  - **全部 16 组在 E5 上的最高 MCC 仅为 `0.0430`**（`mstc_phase2_1_v1__z_fused__no_bridge__raw`，`TP=4, FP=121`，但该组 E3 MCC 仅 `0.1339 < 0.30`），**没有任何一组在纯后处理下达到或超过 `Native_ORTHRUS_seed0 (VMaxOnly)` 的 E5 MCC 参照值 `0.0802`**。

### 2. 关键科学问题直答：`log1p` 是否成功救回 E5 的纯净 4 节点攻击链？为何 E5 MCC 未突破 `0.0802`？

1. **成功拉入高簇（Recall 救回成立）**：在 `mstc_phase2_1_v1` 下，纯净 4 节点真实攻击链（`[GT x2] firefox-54.0.1` + `[GT x1] /run/shm/lc` + `[GT x1] 128.55.12.110:40837->208.203.20.42:80`，`TP=4, FP=0, duration=410.9s`）在 `with_bridge` 下高居 **Rank #2**（`loss_type: raw=11.5707, log1p=2.5314`；`z_fused: raw=33.6687, log1p=3.5458`），在 `no_bridge` 下位于 **Rank #3**（能量完全相同）。在 `raw` KMeans 下，Rank #1 的 `dbus-daemon <-> blueman-mechanism` 极端单尖峰（`30.87 / 89.24`）独占高簇，导致 `with_bridge`（两种信号）与 `loss_type + no_bridge` 全部把该攻击链打入低簇（`TP=0`）；启用 **`log1p`** 后，**上述 3 组配置均成功将纯净 4 节点攻击链拉入高簇（`TP: 0 -> 4`）**！
2. **为何 E5 MCC 仅落于 `0.0151–0.0196`（未能超越 `0.0802`）**：法医剖析揭示了**不可靠单调变换规避的稠密背景能量肩部（Dense Unseen-Benign Shoulder）**：
   - 在 `mstc_phase2_1_v1 + loss_type + with_bridge` 中，Rank #2 攻击链（`raw=11.57, log1p=2.53`）下方紧贴着能量几乎重合的未见良性运维子图：Rank #3 `dbus-daemon -> gconfd-2`（`11.13`, `FP=6`）、Rank #4 `sshd -> -bash x78 -> update-motd`（`10.79`, `FP=130`）、Rank #5 `sudo service vncserver restart`（`10.72`, `FP=26`）、Rank #6 `firefox cache2/crashes`（`9.30`, `FP=222`）及 Ranks #7–#12（`6.55–8.04`, `thunderbird / update-mime-database / sudo service dbus restart` 等，合计 `+215` FP）。
   - `log1p` 在压缩 Rank #1（`30.87 -> 3.46`）的同时也拉开了底尾小能量簇的相对间距，导致 1D `KMeans(K=2)` 将高簇切分点一路下移至 `raw >= 6.55`（`with_bridge` 拉入 **12/27 个子图**，`FP=647`，最终 **E5 MCC = `0.0186`**；`no_bridge` 拉入 **33/45 个子图**，`FP=582`，最终 **E5 MCC = `0.0196`**；`z_fused + with_bridge` 拉入 **13/25 个子图**，`FP=970`，最终 **E5 MCC = `0.0151`**）。
   - 即便假设神谕切分在 Rank #2（仅报 Rank #1 + #2），在 `loss_type + with_bridge` 下由于 Rank #1 本身含 `48` 个 FP 节点，理论天花板 MCC 也仅 `4 / sqrt(52 * 69) = 0.0667 < 0.0802`；而在 `no_bridge` 下 Rank #1 (`FP=7`) + #2 (`FP=7`) + #3 (`TP=4`) 的 Top-3 理论天花板虽可达 `0.1135 > 0.0802`，但 `no_bridge` 会使 E3 攻击链断裂导致 E3 MCC 跌至 `0.1339–0.1962`。
3. **对 E3 的副作用**：在所有 4 组 `with_bridge` 配置上，`log1p` 均不增加 E3 的 `TP`，却多带入 `1–5` 个背景子图，导致 E3 MCC 下降 `0.028–0.103`（如 `Phase 2.1 loss_type with_bridge`: `0.3607 -> 0.2714`；`Phase 2.2 z_fused with_bridge`: `0.3369 -> 0.3093`）。

---

## 二、Protocol 1 (`train_only`) 全量 16 组评测与基线汇总表（`EXPLORATORY_LOCKIN_VERIFICATION`）

### 2.1 `THEIA_E3`（118 GT / 699,295 节点）与 `THEIA_E5`（69 GT / 747,452 节点）双数据集总表

| 配置 / 参照基准 | VAL 50/50 FP (E3/E5) | 门禁 | E3 TP/FP | E3 Prec | E3 Rec | E3 MCC | E3 AUROC | E3 AUPRC | E3 告警子图 | E5 TP/FP | E5 Prec | E5 Rec | E5 MCC | E5 AUROC | E5 AUPRC | E5 告警子图 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`ORTHRUS-ano (paper)`** | — | REF | 8 / 0 | 1.000 | — | **0.2600** | — | — | — | 2 / 0 | 1.000 | — | **0.1700** | — | — | — |
| **`Native_ORTHRUS_seed0 (train_only)`** *(KM / VMO)* | — | REF | 4/20 (10/44) | 0.167/0.185 | 0.034/0.085 | 0.0751 / **0.1252** | 0.7605 | 0.0250 | — | 0/4 (2/7) | 0.000/0.222 | 0.000/0.029 | -0.0000 / **0.0802** | 0.8080 | 0.0069 | — |
| P2.1 · `loss_type` · `with_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 38 / 56 | 0.404 | 0.322 | **0.3607** | 0.8611 | 0.2589 | 7/18 | 0 / 48 | 0.000 | 0.000 | -0.0001 | 0.8417 | 0.0050 | 1/27 |
| P2.1 · `loss_type` · `with_bridge` · `log1p` | 0 / 0 | `PASS_VAL_GATE` | 38 / 128 | 0.229 | 0.322 | 0.2714 | 0.8611 | 0.2589 | 11/18 | 4 / 647 | 0.006 | 0.058 | **0.0186** | 0.8417 | 0.0050 | 12/27 |
| P2.1 · `loss_type` · `no_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 10 / 12 | 0.455 | 0.085 | 0.1962 | 0.8602 | 0.1156 | 4/7 | 0 / 14 | 0.000 | 0.000 | -0.0000 | 0.8417 | 0.0135 | 2/45 |
| P2.1 · `loss_type` · `no_bridge` · `log1p` | 0 / 0 | `PASS_VAL_GATE` | 10 / 12 | 0.455 | 0.085 | 0.1962 | 0.8602 | 0.1156 | 4/7 | 4 / 582 | 0.007 | 0.058 | **0.0196** | 0.8417 | 0.0135 | 33/45 |
| P2.1 · `z_fused` · `with_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 24 / 34 | 0.414 | 0.203 | 0.2900 | 0.7669 | 0.1645 | 5/15 | 0 / 262 | 0.000 | 0.000 | -0.0002 | 0.8640 | 0.0020 | 1/25 |
| P2.1 · `z_fused` · `with_bridge` · `log1p` | 0 / 0 | `PASS_VAL_GATE` | 24 / 98 | 0.197 | 0.203 | 0.1999 | 0.7669 | 0.1645 | 10/15 | 4 / 970 | 0.004 | 0.058 | **0.0151** | 0.8640 | 0.0020 | 13/25 |
| P2.1 · `z_fused` · `no_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 6 / 11 | 0.353 | 0.051 | 0.1339 | 0.7668 | 0.0493 | 4/7 | 4 / 121 | 0.032 | 0.058 | **0.0430** | 0.8640 | 0.0140 | 6/50 |
| P2.1 · `z_fused` · `no_bridge` · `log1p` | 0 / 0 | `PASS_VAL_GATE` | 6 / 11 | 0.353 | 0.051 | 0.1339 | 0.7668 | 0.0493 | 4/7 | 4 / 1049 | 0.004 | 0.058 | **0.0145** | 0.8640 | 0.0140 | 37/50 |
| P2.2 · `loss_type` · `with_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 26 / 35 | 0.426 | 0.220 | **0.3064** | 0.8129 | 0.1569 | 6/25 | 0 / 848 | 0.000 | 0.000 | -0.0003 | 0.9240 | 0.0011 | 10/28 |
| P2.2 · `loss_type` · `with_bridge` · `log1p` | 0 / 0 | `PASS_VAL_GATE` | 26 / 112 | 0.188 | 0.220 | 0.2036 | 0.8129 | 0.1569 | 11/25 | 3 / 869 | 0.003 | 0.043 | **0.0119** | 0.9240 | 0.0011 | 15/28 |
| P2.2 · `loss_type` · `no_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 6 / 5 | 0.545 | 0.051 | 0.1665 | 0.8128 | 0.0841 | 3/6 | 0 / 171 | 0.000 | 0.000 | -0.0001 | 0.9241 | 0.0017 | 9/43 |
| P2.2 · `loss_type` · `no_bridge` · `log1p` | 0 / 0 | `PASS_VAL_GATE` | 6 / 5 | 0.545 | 0.051 | 0.1665 | 0.8128 | 0.0841 | 3/6 | 3 / 387 | 0.008 | 0.043 | **0.0181** | 0.9241 | 0.0017 | 23/43 |
| P2.2 · `z_fused` · `with_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 24 / 19 | 0.558 | 0.203 | **0.3369** | 0.7552 | 0.1435 | 4/15 | 0 / 905 | 0.000 | 0.000 | -0.0003 | 0.9086 | 0.0012 | 9/25 |
| **P2.2 · `z_fused` · `with_bridge` · `log1p` ★** | 0 / 0 | `PASS_VAL_GATE` | 24 / 27 | 0.471 | 0.203 | **0.3093** | 0.7552 | 0.1435 | 5/15 | 3 / 926 | 0.003 | 0.043 | **0.0115** | 0.9086 | 0.0012 | 13/25 |
| P2.2 · `z_fused` · `no_bridge` · `raw` | 0 / 0 | `PASS_VAL_GATE` | 9 / 15 | 0.375 | 0.076 | 0.1691 | 0.7552 | 0.0752 | 6/7 | 3 / 224 | 0.013 | 0.043 | **0.0238** | 0.9086 | 0.0017 | 22/48 |
| P2.2 · `z_fused` · `no_bridge` · `log1p` | 0 / 0 | `PASS_VAL_GATE` | 9 / 15 | 0.375 | 0.076 | 0.1691 | 0.7552 | 0.0752 | 6/7 | 3 / 676 | 0.004 | 0.043 | **0.0136** | 0.9086 | 0.0017 | 31/48 |

*(注：★ 标注按「`PASS_VAL_GATE` → `E3 MCC > 0.30` → 最大化 `E5 MCC`」词典序选出的唯一候选 `mstc_phase2_2_v1__z_fused__with_bridge__log1p`；但它与全部 16 组均未达到 `E5 MCC > 0.0802`，详情见第四节推荐对比。`Subgraph_VMaxOnly` 完整指标见 `step1_lockin_metrics.json`。)*

---

## 三、E5 TEST 候选子图 Top-10 逐簇法医剖析（`mstc_phase2_1_v1`，`PASS_VAL_GATE`）

以下给出 `mstc_phase2_1_v1` 下全部 4 组 `(signal, bridge_mode)`（重点聚焦综合表现最优的前 3 组：`loss_type + with_bridge`、`loss_type + no_bridge`、`z_fused + no_bridge`，并附 `z_fused + with_bridge` 完整对照）在 E5 TEST 中排名前 10 的候选子图（$S(G_k) > S_{\max}^{\text{val}}$）逐簇对照明细：

### 3.1 `mstc_phase2_1_v1 + loss_type + with_bridge`（全场 E3 MCC 最高 `0.3607`；E5 攻击链 Rank #2）

- 正常 VAL 冻结参数：`tau_ev = 2.0082`，`S_max_val = 1.6541`，候选子图 `27` / 合格子图 `33`。
- `KMeans(raw)`：质心 `[5.997, 30.868]`，高簇下界 `raw >= 30.8681` → 告警 `1` 个子图，**`TP=0, FP=48, E5 MCC=-0.0001`**。
- `KMeans(log1p)`：质心 `[1.534, 2.381]`，高簇下界 `raw >= 6.5503` → 告警 `12` 个子图，**`TP=4, FP=647, E5 MCC=0.0186`**。

| Rank | raw $S(G_k)$ | $\log(1+S(G_k))$ | KMeans(raw)簇 | KMeans(log1p)簇 | $\lvert V_{\text{active}} \rvert$ | TP | FP | Top-3 代表节点模板 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 30.8681 | 3.4616 | `HIGH` | `HIGH` | 48 | 0 | 48 | `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation=ups...` (x2); `file:/usr/lib/blueman/blueman-mechanism`; `subject:/usr/lib/x86_64-linux-gnu/tumbler-1/tumblerd` |
| **#2** | 11.5707 | 2.5314 | `LOW` | `HIGH` | 4 | **4** | 0 | [GT x2] `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x2); [GT x1] `file:/run/shm/lc`; [GT x1] `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` |
| #3 | 11.1322 | 2.4959 | `LOW` | `HIGH` | 6 | 0 | 6 | `subject:/bin/dbus-daemon //bin/dbus-daemon --fork --print-pid <NUM> -...`; `file:/usr/lib/x86_64-linux-gnu/gconf/gconfd-2`; `file:/home/admin/.gconf/desktop/gnome/url-handlers/http/%gconf.xml` |
| #4 | 10.7933 | 2.4675 | `LOW` | `HIGH` | 130 | 0 | 130 | `subject:/usr/sbin/sshd sshd: <USER>@<TTY>`; `subject:/bin/bash -bash` (x78); `subject:/bin/run-parts run-parts --lsbsysinit /etc/update-motd.d` (x6) |
| #5 | 10.7248 | 2.4617 | `LOW` | `HIGH` | 26 | 0 | 26 | `subject:/usr/bin/sudo sudo service vncserver restart`; `file:/etc/init.d/vncserver`; `subject:/usr/bin/dbus-launch dbus-launch --sh-syntax --exit-with-session` |
| #6 | 9.2967 | 2.3318 | `LOW` | `HIGH` | 222 | 0 | 222 | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x10); `file:/home/admin/.mozilla/firefox/<PROFILE>.default/crashes/store.jso...`; `file:/home/admin/.cache/mozilla/firefox/<PROFILE>.default/cache2/inde...` |
| #7 | 8.0424 | 2.2019 | `LOW` | `HIGH` | 17 | 0 | 17 | `subject:/usr/lib/thunderbird/thunderbird` (x5); `file:/home/admin/.thunderbird/<PROFILE>.default/sessionCheckpoints.js...` (x2); `file:/home/admin/.thunderbird/<PROFILE>.default/crashes/store.json.mo...` |
| #8 | 8.0353 | 2.2011 | `LOW` | `HIGH` | 29 | 0 | 29 | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x6); `subject:/usr/bin/xfrun4 --daemon`; `file:/usr/bin/update-mime-database` |
| #9 | 7.8778 | 2.1836 | `LOW` | `HIGH` | 17 | 0 | 17 | `subject:/usr/lib/thunderbird/thunderbird` (x5); `file:/home/admin/.cache/thunderbird/<PROFILE>.default/startupCache/<C...`; `file:/home/admin/.thunderbird/<PROFILE>.default/datareporting/session...` |
| #10 | 7.6997 | 2.1633 | `LOW` | `HIGH` | 53 | 0 | 53 | `subject:/usr/bin/sudo sudo service dbus restart`; `file:/usr/sbin/service`; `subject:/sbin/init` (x3) |

### 3.2 `mstc_phase2_1_v1 + loss_type + no_bridge`（E5 攻击链 Rank #3；`log1p` E5 MCC `0.0196`）

- 正常 VAL 冻结参数：`tau_ev = 2.0082`，`S_max_val = 0.0000`，候选子图 `45` / 合格子图 `45`。
- `KMeans(raw)`：质心 `[4.349, 21.727]`，高簇下界 `raw >= 16.1352` → 告警 `2` 个子图，**`TP=0, FP=14, E5 MCC=-0.0000`**。
- `KMeans(log1p)`：质心 `[0.786, 1.905]`，高簇下界 `raw >= 2.9211` → 告警 `33` 个子图，**`TP=4, FP=582, E5 MCC=0.0196`**。

| Rank | raw $S(G_k)$ | $\log(1+S(G_k))$ | KMeans(raw)簇 | KMeans(log1p)簇 | $\lvert V_{\text{active}} \rvert$ | TP | FP | Top-3 代表节点模板 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 27.3183 | 3.3435 | `HIGH` | `HIGH` | 7 | 0 | 7 | `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation=ups...` (x2); `file:/usr/lib/blueman/blueman-mechanism`; `file:/usr/share/pyshared/dbus/_dbus.py` |
| #2 | 16.1352 | 2.8411 | `HIGH` | `HIGH` | 7 | 0 | 7 | `subject:/usr/lib/x86_64-linux-gnu/tumbler-1/tumblerd`; `file:/usr/lib/x86_64-linux-gnu/gstreamer0.10/gstreamer-0.10/gst-plugi...`; `subject:/usr/bin/xfce4-volumed xfce4-volumed` |
| **#3** | 11.5707 | 2.5314 | `LOW` | `HIGH` | 4 | **4** | 0 | [GT x2] `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x2); [GT x1] `file:/run/shm/lc`; [GT x1] `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` |
| #4 | 11.1322 | 2.4959 | `LOW` | `HIGH` | 6 | 0 | 6 | `subject:/bin/dbus-daemon //bin/dbus-daemon --fork --print-pid <NUM> -...`; `file:/usr/lib/x86_64-linux-gnu/gconf/gconfd-2`; `file:/home/admin/.gconf/desktop/gnome/url-handlers/http/%gconf.xml` |
| #5 | 9.5699 | 2.3580 | `LOW` | `HIGH` | 79 | 0 | 79 | `subject:/usr/sbin/sshd sshd: <USER>@<TTY>`; `subject:/bin/bash -bash` (x75); `subject:/usr/sbin/sshd sshd: admin [priv]` |
| #6 | 8.9154 | 2.2941 | `LOW` | `HIGH` | 22 | 0 | 22 | `subject:/bin/run-parts run-parts --lsbsysinit /etc/update-motd.d` (x5); `subject:/bin/dash /bin/sh /usr/lib/update-notifier/update-motd-fsck-a...` (x3); `subject:/bin/dash /bin/sh -e /usr/lib/update-manager/release-upgrade-...` |
| #7 | 6.8299 | 2.0579 | `LOW` | `HIGH` | 10 | 0 | 10 | `subject:/bin/su su admin -c /usr/bin/vncserver -name my-vnc-server -d...`; `file:/usr/bin/vnc4server`; `subject:/bin/su su admin -c /usr/bin/vncserver -kill :1` |
| #8 | 6.5521 | 2.0218 | `LOW` | `HIGH` | 11 | 0 | 11 | `subject:/usr/bin/Thunar Thunar --sm-client-id 25324d5b1-d537-4d7a-abe...`; `file:/home/admin/out10`; `file:/home/admin/out250` |
| #9 | 6.5351 | 2.0196 | `LOW` | `HIGH` | 5 | 0 | 5 | `subject:/usr/lib/thunderbird/thunderbird`; `file:/home/admin/.cache/thunderbird/<PROFILE>.default/Cache/_CACHE_001_`; `file:/home/admin/.cache/thunderbird/<PROFILE>.default/Cache/_CACHE_002_` |
| #10 | 6.5130 | 2.0166 | `LOW` | `HIGH` | 4 | 0 | 4 | `subject:/usr/bin/sudo sudo service vncserver restart`; `file:/etc/init.d/vncserver`; `subject:/bin/dash /bin/sh -e /etc/init.d/vncserver restart` (x2) |

### 3.3 `mstc_phase2_1_v1 + z_fused + no_bridge`（全场 E5 MCC 最高 `0.0430`；E5 攻击链 Rank #3）

- 正常 VAL 冻结参数：`tau_ev = 4.6639`，`S_max_val = 0.0000`，候选子图 `50` / 合格子图 `50`。
- `KMeans(raw)`：质心 `[10.777, 41.399]`，高簇下界 `raw >= 27.1376` → 告警 `6` 个子图，**`TP=4, FP=121, E5 MCC=0.0430`**。
- `KMeans(log1p)`：质心 `[1.314, 2.83]`，高簇下界 `raw >= 7.6037` → 告警 `37` 个子图，**`TP=4, FP=1049, E5 MCC=0.0145`**。

| Rank | raw $S(G_k)$ | $\log(1+S(G_k))$ | KMeans(raw)簇 | KMeans(log1p)簇 | $\lvert V_{\text{active}} \rvert$ | TP | FP | Top-3 代表节点模板 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 79.1055 | 4.3833 | `HIGH` | `HIGH` | 7 | 0 | 7 | `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation=ups...` (x2); `file:/usr/lib/blueman/blueman-mechanism`; `file:/usr/share/pyshared/dbus/_dbus.py` |
| #2 | 47.0827 | 3.8729 | `HIGH` | `HIGH` | 7 | 0 | 7 | `subject:/usr/lib/x86_64-linux-gnu/tumbler-1/tumblerd`; `file:/usr/lib/x86_64-linux-gnu/gstreamer0.10/gstreamer-0.10/gst-plugi...`; `subject:/usr/bin/xfce4-volumed xfce4-volumed` |
| **#3** | 33.6687 | 3.5458 | `HIGH` | `HIGH` | 4 | **4** | 0 | [GT x2] `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x2); [GT x1] `file:/run/shm/lc`; [GT x1] `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` |
| #4 | 32.9450 | 3.5247 | `HIGH` | `HIGH` | 6 | 0 | 6 | `subject:/bin/dbus-daemon //bin/dbus-daemon --fork --print-pid <NUM> -...`; `file:/usr/lib/x86_64-linux-gnu/gconf/gconfd-2`; `file:/home/admin/.gconf/desktop/gnome/url-handlers/http/%gconf.xml` |
| #5 | 28.4564 | 3.3829 | `HIGH` | `HIGH` | 79 | 0 | 79 | `subject:/usr/sbin/sshd sshd: <USER>@<TTY>`; `subject:/bin/bash -bash` (x75); `subject:/usr/sbin/sshd sshd: admin [priv]` |
| #6 | 27.1376 | 3.3371 | `HIGH` | `HIGH` | 22 | 0 | 22 | `subject:/bin/run-parts run-parts --lsbsysinit /etc/update-motd.d` (x5); `subject:/bin/dash /bin/sh -e /usr/lib/update-notifier/update-motd-hwe...` (x7); `subject:/bin/dash /bin/sh -e /usr/lib/update-manager/release-upgrade-...` |
| #7 | 20.7715 | 3.0806 | `LOW` | `HIGH` | 10 | 0 | 10 | `subject:/bin/su su admin -c /usr/bin/vncserver -name my-vnc-server -d...`; `file:/usr/bin/vnc4server`; `subject:/bin/su su admin -c /usr/bin/vncserver -kill :1` |
| #8 | 19.6411 | 3.0273 | `LOW` | `HIGH` | 13 | 0 | 13 | `subject:/usr/bin/Thunar Thunar --sm-client-id 25324d5b1-d537-4d7a-abe...`; `file:/home/admin/out10`; `file:/home/admin/out250` |
| #9 | 19.6215 | 3.0263 | `LOW` | `HIGH` | 4 | 0 | 4 | `subject:/usr/bin/sudo sudo service vncserver restart`; `file:/etc/init.d/vncserver`; `subject:/bin/dash /bin/sh -e /etc/init.d/vncserver restart` (x2) |
| #10 | 19.1022 | 3.0008 | `LOW` | `HIGH` | 87 | 0 | 87 | `netflow:ip_pub_128_55:port_EPHEM->ip_pub_216_66:port_80` (x44); `subject:/usr/local/lib/firefox-54.0.1/firefox firefox`; `netflow:ip_pub_128_55:port_EPHEM->ip_pub_206_16:port_80` (x2) |

### 3.4 `mstc_phase2_1_v1 + z_fused + with_bridge`（完整对照；E5 攻击链 Rank #2）

- 正常 VAL 冻结参数：`tau_ev = 4.6639`，`S_max_val = 7.9937`，候选子图 `25` / 合格子图 `33`。
- `KMeans(raw)`：质心 `[18.715, 89.239]`，高簇下界 `raw >= 89.2390` → 告警 `1` 个子图，**`TP=0, FP=262, E5 MCC=-0.0002`**。
- `KMeans(log1p)`：质心 `[2.533, 3.351]`，高簇下界 `raw >= 18.9849` → 告警 `13` 个子图，**`TP=4, FP=970, E5 MCC=0.0151`**。

| Rank | raw $S(G_k)$ | $\log(1+S(G_k))$ | KMeans(raw)簇 | KMeans(log1p)簇 | $\lvert V_{\text{active}} \rvert$ | TP | FP | Top-3 代表节点模板 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| #1 | 89.2390 | 4.5025 | `HIGH` | `HIGH` | 262 | 0 | 262 | `subject:/bin/dbus-daemon dbus-daemon --system --fork --activation=ups...` (x2); `file:/usr/lib/blueman/blueman-mechanism`; `subject:/usr/lib/x86_64-linux-gnu/tumbler-1/tumblerd` |
| **#2** | 33.6687 | 3.5458 | `LOW` | `HIGH` | 4 | **4** | 0 | [GT x2] `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x2); [GT x1] `file:/run/shm/lc`; [GT x1] `netflow:ip_pub_128_55:port_EPHEM->ip_pub_208_203:port_80` |
| #3 | 32.9450 | 3.5247 | `LOW` | `HIGH` | 6 | 0 | 6 | `subject:/bin/dbus-daemon //bin/dbus-daemon --fork --print-pid <NUM> -...`; `file:/usr/lib/x86_64-linux-gnu/gconf/gconfd-2`; `file:/home/admin/.gconf/desktop/gnome/url-handlers/http/%gconf.xml` |
| #4 | 32.3986 | 3.5085 | `LOW` | `HIGH` | 130 | 0 | 130 | `subject:/usr/sbin/sshd sshd: <USER>@<TTY>`; `subject:/bin/bash -bash` (x78); `subject:/bin/run-parts run-parts --lsbsysinit /etc/update-motd.d` (x6) |
| #5 | 32.2354 | 3.5036 | `LOW` | `HIGH` | 26 | 0 | 26 | `subject:/usr/bin/sudo sudo service vncserver restart`; `file:/etc/init.d/vncserver`; `subject:/usr/bin/dbus-launch dbus-launch --sh-syntax --exit-with-session` |
| #6 | 23.8376 | 3.2124 | `LOW` | `HIGH` | 44 | 0 | 44 | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x6); `subject:/usr/bin/xfrun4 --daemon`; `file:/usr/bin/update-mime-database` |
| #7 | 23.4967 | 3.1985 | `LOW` | `HIGH` | 17 | 0 | 17 | `subject:/usr/lib/thunderbird/thunderbird` (x5); `file:/home/admin/.thunderbird/<PROFILE>.default/sessionCheckpoints.js...` (x2); `file:/home/admin/.thunderbird/<PROFILE>.default/crashes/store.json.mo...` |
| #8 | 23.0811 | 3.1814 | `LOW` | `HIGH` | 17 | 0 | 17 | `subject:/usr/lib/thunderbird/thunderbird` (x5); `file:/home/admin/.cache/thunderbird/<PROFILE>.default/startupCache/<C...`; `subject:/usr/bin/xfrun4 --daemon` |
| #9 | 23.0349 | 3.1795 | `LOW` | `HIGH` | 53 | 0 | 53 | `subject:/usr/bin/sudo sudo service dbus restart`; `file:/usr/sbin/service`; `subject:/sbin/init` (x3) |
| #10 | 21.3335 | 3.1061 | `LOW` | `HIGH` | 63 | 0 | 63 | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` (x5); `file:/home/admin/.cache/mozilla/firefox/<PROFILE>.default/cache2/inde...`; `file:/home/admin/.mozilla/firefox/<PROFILE>.default/sessionstore.js` |

---

## 四、唯一候选锁版配置与人工确认建议

### 4.1 严格按词典序选出的唯一候选（写入 `FROZEN_FRAMEWORK_SPEC_CANDIDATE.json`）

- **候选配置 ID**：`mstc_phase2_2_v1__z_fused__with_bridge__log1p`（`Phase 2.2` + `z_fused` + `with_bridge` + `hourly_15.0/h` + `kmeans_energy_transform="log1p"`）
- **门禁状态**：`PASS_VAL_GATE`（VAL 50/50 FP = `0 / 0`）；`E3 MCC = 0.3093 > 0.30`（`TP=24, FP=27, P=0.471`）；`E5 TP = 3, FP = 926, MCC = 0.0115`（**未超过 `Native_ORTHRUS_seed0` 的 `0.0802`**，`lockin_gate_passed = false`）。
- **入选理由（按既定规则）**：在全部 16 组均未越过 E5 `0.0802` 门槛的前提下，严格满足前两道硬条件（`PASS_VAL_GATE` 且 `E3 MCC > 0.30`）的配置仅 4 组；其中本组是**唯一能在 E5 取得正召回（`TP=3`）与正 MCC（`+0.0115`）的配置**（其余 3 组 E5 均为 `TP=0, MCC < 0`）。

### 4.2 关键备选方案对比（供人工决策是否直接锁版或先做定向修复）

| 决策路线 | 配置 ID | E3 (TP/FP, MCC, AUPRC) | E5 (TP/FP, MCC, AUPRC) | 优缺点与适用场景 |
| :--- | :--- | :---: | :---: | :--- |
| **规则候选（默认写入 Candidate JSON）** | `mstc_phase2_2_v1__z_fused__with_bridge__log1p` | `24/27`, **`0.3093`**, `0.1435` | `3/926`, **`+0.0115`**, `0.0012` | 唯一同时满足 `E3>0.30` 且 `E5 TP>0`；但 E5 FP 高（`926`），未超 `0.0802` |
| **强排序/最高 E3 路线** | `mstc_phase2_1_v1__loss_type__with_bridge__raw` | **`38/56`**, **`0.3607`**, **`0.2589`** | `0/48`, `-0.0001`, `0.0050` | 全场最高 E3 MCC/Recall/AUPRC，且 E5 纯攻击链已排 **Rank #2**（仅被 Rank #1 `blueman` 单尖峰压制）；若后续压制 Rank #1 `blueman` 或改用子图结构质量判别，E5 上限最高 |
| **原冻结基线（高 E3 精度）** | `mstc_phase2_2_v1__z_fused__with_bridge__raw` | `24/19`, `0.3369`, `0.1435` | `0/905`, `-0.0003`, `0.0012` | E3 Precision 最高（`0.558`），但 E5 攻击链已退至 Rank #12，纯后处理难以救回 |
| **全场最高 E5 MCC（不满足 E3>0.30）** | `mstc_phase2_1_v1__z_fused__no_bridge__raw` | `6/11`, `0.1339`, `0.0493` | **`4/121`**, **`0.0430`**, **`0.0140`** | 揭示 `no_bridge` 可把 E5 FP 压低 8 倍至 `121`（且 `raw` 即可召回 `TP=4`），但牺牲了 E3 桥接召回 |

### 4.3 停机与下一步建议

- **已严格停机**：未覆盖 `/tmp/orthrus-nta-p0-20261120/analyses/dual_protocol_freeze_20261122/FROZEN_FRAMEWORK_SPEC.json`，未启动第二步消融或跨骨干训练，等待人工确认。
- **科学根因提示**：本轮穷举验证明确排除了「仅靠 `log1p` 尾部阻尼即可把 E5 MCC 推过 `0.0802`」的假设——根因在于 `Phase 2.1` 中 E5 真实 4 节点攻击链虽已进入 Top-2/Top-3，但其正下方存在能量仅差 `0.4–0.8` 的 `sshd/-bash`（130 节点）、`firefox cache2`（222 节点）等未见良性大簇，导致任意单调 1D KMeans 都无法在拉入 Rank #2 的同时屏蔽 Ranks #3–#12。下一步若要真正让 E5 显著超越 `0.0802`，应基于本次法医证据由您决定：是先接受当前最强 `E3>0.30` 候选推进第二步消融/跨骨干，还是先针对「大扇出/高节点数未见良性簇（如 130 节点 `sshd/-bash`、222 节点 `firefox`）vs 紧凑 4 节点跨类型攻击链」的结构密度/规模惩罚或上游信号做一次定向改进。
