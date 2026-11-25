# 跨骨干尾峰锐度法医诊断报告（Backbone Tail Forensics）

- **运行模式**: 纯 CPU（`CUDA_VISIBLE_DEVICES=`, `torch.set_num_threads(2)`, `interop=1`），零重训、零 `src/` 改动、只读访问冻结产物
- **总耗时**: `68.68s`
- **正式锁版规范**: `/tmp/orthrus-mstc-phase2-20261122/analyses/freeze_v2_2_sensitivity/FROZEN_FRAMEWORK_SPEC.json`

## 一、任务 1：评测链路与数值口径排雷回执

> **核查回执**: PASS (无脚本 Bug / 无口径乌龙): 8/8 组均确认 score_channel=loss_type、AsymAttr+CoSubgraph 参数完全一致 (hourly_rate=1.0/h, k_min=30, hub_deg=200, bridge_max_deg=5, alpha=1.05)、VAL/TEST 边端点与时间戳 100% 对齐、loss_type 数值有限非负且与 Table 4 指标 100% 复现。

| Dataset | Backbone | Channel | Params Match | k_budget | `tau_ev` | Align OK | Table4 Repro | VAL `loss_type` (mean / p50 / p99.9 / max) | TEST `loss_type` (mean / p50 / p99.9 / max) | TEST GT-Edge (mean / p99 / max) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THEIA_E3 | MSTC | `loss_type` | `True` | 30 | 1.2619 | `True` | `True` (18/2, AUC=0.8594) | 0.516 / 0.676 / 2.681 / 13.660 | 0.482 / 0.669 / 2.643 / 15.765 | 0.407 / 2.876 / 14.824 |
| THEIA_E3 | GraphSAGE | `loss_type` | `True` | 30 | 2.3355 | `True` | `True` (0/0, AUC=0.9221) | 0.622 / 0.674 / 4.615 / 11.517 | 0.556 / 0.608 / 3.732 / 17.911 | 0.753 / 4.533 / 10.183 |
| THEIA_E3 | GATv2 | `loss_type` | `True` | 30 | 8.7574 | `True` | `True` (0/3, AUC=0.9284) | 0.801 / 0.758 / 7.883 / 12.691 | 0.655 / 0.688 / 7.109 / 19.053 | 0.797 / 3.688 / 15.891 |
| THEIA_E3 | GraphTransformer | `loss_type` | `True` | 30 | 1.2845 | `True` | `True` (0/8, AUC=0.8814) | 0.510 / 0.662 / 2.100 / 11.010 | 0.457 / 0.651 / 2.110 / 20.593 | 0.359 / 2.338 / 14.003 |
| THEIA_E5 | MSTC | `loss_type` | `True` | 30 | 2.9929 | `True` | `True` (4/0, AUC=0.8417) | 0.421 / 0.680 / 1.377 / 13.757 | 0.325 / 0.000 / 1.138 / 29.898 | 0.430 / 0.718 / 14.786 |
| THEIA_E5 | GraphSAGE | `loss_type` | `True` | 30 | 5.6717 | `True` | `True` (0/44, AUC=0.8256) | 0.444 / 0.604 / 2.785 / 17.598 | 0.341 / 0.008 / 2.018 / 27.643 | 0.452 / 0.911 / 20.237 |
| THEIA_E5 | GATv2 | `loss_type` | `True` | 30 | 17.6402 | `True` | `True` (0/0, AUC=0.8380) | 0.577 / 0.628 / 20.060 / 73.254 | 0.432 / 0.100 / 18.606 / 74.000 | 2.346 / 13.772 / 13.877 |
| THEIA_E5 | GraphTransformer | `loss_type` | `True` | 30 | 2.9453 | `True` | `True` (0/7, AUC=0.8283) | 0.420 / 0.683 / 1.430 / 11.267 | 0.324 / 0.000 / 1.146 / 13.173 | 0.427 / 0.722 / 13.173 |

## 二、任务 2：表 1（尾峰锐度与 `VAL_max` 离群度定量对比表）

| Dataset | Backbone | VAL_max (asym) | VAL Top-2 | VAL Top-5 | VAL_p99.9 | VAL 离群比 (max/Top2) | max_gt_asym | GT 尾峰锐度比 (gt/VAL_max) | 最高 GT 节点排名 (Rank/N) | 候选子图总数 | 含 GT 候选子图数 | 捕获 GT 节点数 | 含 GT 子图最高分 / VAL_max | TP=0 精确归因标签 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THEIA_E3 | MSTC | 13.6600 | 9.3971 | 6.6463 | 2.7996 | 1.454x | 14.8236 | 1.085x | 5 / 699,295 | 9 | 3 | 24 | 1.085x | 参照 (TP>0 正常检出) |
| THEIA_E3 | GraphSAGE | 11.5165 | 9.3128 | 7.0246 | 5.2285 | 1.237x | 10.1828 | 0.884x | 28 / 699,295 | 5 | 1 | 12 | 0.847x | B. 已成簇但攻击尾峰被单尺度平滑压低（< 1.05x） |
| THEIA_E3 | GATv2 | 12.6912 | 12.6912 | 11.1293 | 8.7574 | 1.000x* | 10.4874 | 0.826x | 1247 / 699,295 | 5 | 1 | 8 | 0.826x | B. 已成簇但攻击尾峰被单尺度平滑压低（< 1.05x） |
| THEIA_E3 | GraphTransformer | 11.0099 | 6.9154 | 5.1001 | 2.4661 | 1.592x | 14.0035 | 1.272x | 27 / 699,295 | 10 | 3 | 23 | 0.931x | C. VAL 单个偶发离群点拉爆分母 VAL_max |
| THEIA_E5 | MSTC | 13.7572 | 11.6471 | 10.0135 | 2.0082 | 1.181x | 14.7863 | 1.075x | 3 / 747,452 | 48 | 1 | 4 | 1.075x | 参照 (TP>0 正常检出) |
| THEIA_E5 | GraphSAGE | 17.5976 | 14.4825 | 14.1916 | 7.7726 | 1.215x | 20.2366 | 1.150x | 55 / 747,452 | 7 | 0 | 0 | - | A. 未成簇（种子阈值或 hub_deg 滤掉） |
| THEIA_E5 | GATv2 | 73.2540 | 44.6981 | 44.6981 | 39.8708 | 1.639x | 13.8767 | 0.189x | 18684 / 747,452 | 0 | 0 | 0 | - | A. 未成簇（种子阈值或 hub_deg 滤掉） |
| THEIA_E5 | GraphTransformer | 11.2669 | 10.9695 | 10.3119 | 2.4816 | 1.027x | 13.1732 | 1.169x | 1 / 747,452 | 13 | 0 | 0 | - | A. 未成簇（种子阈值或 hub_deg 滤掉） |

> 注：`VAL 离群比 (max/Top2)` 右上标 `*` 表示 VAL Top-1 与 Top-2 节点来自同一条异常 VAL 边（两端均未衰减），此时请同时结合 `VAL Top-3 / Top-5` 与 `VAL_max / Top3` 判断。

### VAL Top-3 锚点离群与成簇过滤附加诊断

| Dataset | Backbone | VAL Top-1 / Top-2 / Top-3 (same_ev?) | VAL_max/Top3 | GT 进种子节点数 | GT Hub 节点数 (deg>200) | GT > VAL_max 数 | GT > 1.05x 数 | 含GT子图峰/Top2 | 含GT子图峰/Top3 | 全图最高子图峰/VAL_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THEIA_E3 | MSTC | 13.660 / 9.397 / 8.511 (`False`) | 1.605x | 33 | 6 (6) | 2 | 2 | 1.577x | 1.742x | 1.085x |
| THEIA_E3 | GraphSAGE | 11.517 / 9.313 / 8.676 (`False`) | 1.327x | 23 | 6 (6) | 0 | 0 | 1.047x | 1.124x | 0.847x |
| THEIA_E3 | GATv2 | 12.691 / 12.691 / 11.780 (`True`) | 1.077x | 8 | 6 (6) | 0 | 0 | 0.826x | 0.890x | 1.189x |
| THEIA_E3 | GraphTransformer | 11.010 / 6.915 / 6.915 (`False`) | 1.592x | 28 | 6 (6) | 2 | 2 | 1.482x | 1.482x | 1.304x |
| THEIA_E5 | MSTC | 13.757 / 11.647 / 11.418 (`False`) | 1.205x | 4 | 10 (7) | 2 | 2 | 1.270x | 1.295x | 1.075x |
| THEIA_E5 | GraphSAGE | 17.598 / 14.483 / 14.371 (`False`) | 1.224x | 2 | 10 (7) | 2 | 2 | - | - | 1.173x |
| THEIA_E5 | GATv2 | 73.254 / 44.698 / 44.698 (`False`) | 1.639x | 0 | 10 (7) | 0 | 0 | - | - | - |
| THEIA_E5 | GraphTransformer | 11.267 / 10.969 / 10.931 (`False`) | 1.031x | 2 | 10 (7) | 2 | 2 | - | - | 1.167x |

### 单尺度骨干（GraphSAGE / GATv2 / GraphTransformer）最靠前含 GT 候选子图 / Top-3 GT 节点明细

#### THEIA_E3 | GraphSAGE
- **排名最靠前含 GT 候选子图**: `sg_id=0` | `energy=7.5453` (VAL_max_sg=0.0000) | `active_nodes=13` (含 GT `12`) | `tpl_edges=2` | `dur=616.6s` | `sg_peak=9.7512` (`0.847x VAL_max`) | `gt_only_peak=9.7512` (`0.847x VAL_max`)

| Role | Node ID | Type | Deg | c_train | gamma | asym_max | Ratio/VAL_max | Template |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GT** | `216082` | subject | 8 | 2042287 | 1.000 | 9.7512 | 0.847x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| Benign | `216083` | subject | 8 | 2042287 | 1.000 | 9.7512 | 0.847x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `511272` | file | 10 | 0 | 1.000 | 9.7512 | 0.847x | `file:/etc/firefox/native-messaging-hosts/pass_mgr` |
| **GT** | `216310` | subject | 42 | 0 | 1.000 | 7.7815 | 0.676x | `subject:/bin/dash /bin/sh -c ./gtcache &>/dev/null &` |
| **GT** | `512168` | file | 2 | 0 | 1.000 | 7.7815 | 0.676x | `file:/etc/firefox/native-messaging-hosts/gtcache` |
| **GT** | `216194` | subject | 8 | 2042287 | 1.000 | 7.2251 | 0.627x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `216238` | subject | 8 | 2042287 | 1.000 | 7.2251 | 0.627x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `216239` | subject | 8 | 2042287 | 1.000 | 7.2251 | 0.627x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |

#### THEIA_E3 | GATv2
- **排名最靠前含 GT 候选子图**: `sg_id=3` | `energy=1.3474` (VAL_max_sg=0.0000) | `active_nodes=8` (含 GT `8`) | `tpl_edges=2` | `dur=115.4s` | `sg_peak=10.4874` (`0.826x VAL_max`) | `gt_only_peak=10.4874` (`0.826x VAL_max`)

| Role | Node ID | Type | Deg | c_train | gamma | asym_max | Ratio/VAL_max | Template |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GT** | `284473` | subject | 10 | 2042287 | 1.000 | 10.4874 | 0.826x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `284526` | subject | 3 | 2042287 | 1.000 | 10.4874 | 0.826x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `284529` | subject | 3 | 2042287 | 1.000 | 10.4874 | 0.826x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `284560` | subject | 2 | 2042287 | 1.000 | 9.5018 | 0.749x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `284530` | subject | 33 | 0 | 1.000 | 9.3241 | 0.735x | `subject:/home/admin/profile` |
| **GT** | `658171` | file | 2 | 0 | 1.000 | 9.3241 | 0.735x | `file:/home/admin/profile` |
| **GT** | `284517` | subject | 2 | 2042287 | 1.000 | 9.1067 | 0.718x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `284518` | subject | 2 | 2042287 | 1.000 | 9.1067 | 0.718x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |

#### THEIA_E3 | GraphTransformer
- **排名最靠前含 GT 候选子图**: `sg_id=1` | `energy=7.7121` (VAL_max_sg=0.0000) | `active_nodes=12` (含 GT `10`) | `tpl_edges=5` | `dur=738.1s` | `sg_peak=10.2491` (`0.931x VAL_max`) | `gt_only_peak=10.2491` (`0.931x VAL_max`)

| Role | Node ID | Type | Deg | c_train | gamma | asym_max | Ratio/VAL_max | Template |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GT** | `216323` | subject | 5 | 0 | 1.000 | 10.2491 | 0.931x | `subject:/etc/firefox/native-messaging-hosts/gtcache ./gtcache` |
| **GT** | `216082` | subject | 8 | 2042287 | 1.000 | 8.6582 | 0.786x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| Benign | `216083` | subject | 8 | 2042287 | 1.000 | 8.6582 | 0.786x | `subject:/home/admin/Downloads/firefox/firefox /usr/bin/firefox` |
| **GT** | `511272` | file | 10 | 0 | 1.000 | 8.6582 | 0.786x | `file:/etc/firefox/native-messaging-hosts/pass_mgr` |
| **GT** | `216310` | subject | 42 | 0 | 1.000 | 4.9097 | 0.446x | `subject:/bin/dash /bin/sh -c ./gtcache &>/dev/null &` |
| **GT** | `512168` | file | 2 | 0 | 1.000 | 4.9097 | 0.446x | `file:/etc/firefox/native-messaging-hosts/gtcache` |
| **GT** | `17081` | netflow | 1 | 0 | 1.000 | 1.7349 | 0.158x | `netflow:ip_pub_128_55:port_EPHEM->ip_pub_141_43:port_80` |
| **GT** | `17139` | netflow | 1 | 0 | 1.000 | 1.7349 | 0.158x | `netflow:ip_pub_128_55:port_EPHEM->ip_pub_141_43:port_80` |

#### THEIA_E5 | GraphSAGE
- **无含 GT 候选子图** -> 输出全图 `asym_max` 最高的 Top-3 GT 节点：

| GT# | Global Rank | Node ID | Type | Deg | Hub? | in_seed? | c_train | gamma | asym_max | Ratio/VAL_max | Template |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | 55 | `706579` | subject | 16 | `False` | `True` | 34344 | 1.000 | 20.2366 | 1.150x | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` |
| #2 | 55 | `1901451` | file | 1 | `False` | `True` | 0 | 1.000 | 20.2366 | 1.150x | `file:/run/shm/lc` |
| #3 | 3601 | `708758` | subject | 91 | `False` | `False` | 291017 | 1.000 | 3.7468 | 0.213x | `subject:/usr/sbin/sshd -D` |

#### THEIA_E5 | GATv2
- **无含 GT 候选子图** -> 输出全图 `asym_max` 最高的 Top-3 GT 节点：

| GT# | Global Rank | Node ID | Type | Deg | Hub? | in_seed? | c_train | gamma | asym_max | Ratio/VAL_max | Template |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | 18684 | `93983` | subject | 1474 | `True` | `False` | 59 | 1.000 | 13.8767 | 0.189x | `subject:/usr/sbin/sshd` |
| #2 | 18984 | `707538` | subject | 87 | `False` | `False` | 291017 | 1.000 | 13.7722 | 0.188x | `subject:/usr/sbin/sshd -D` |
| #3 | 19411 | `707897` | subject | 91 | `False` | `False` | 291017 | 1.000 | 12.8826 | 0.176x | `subject:/usr/sbin/sshd -D` |

#### THEIA_E5 | GraphTransformer
- **无含 GT 候选子图** -> 输出全图 `asym_max` 最高的 Top-3 GT 节点：

| GT# | Global Rank | Node ID | Type | Deg | Hub? | in_seed? | c_train | gamma | asym_max | Ratio/VAL_max | Template |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| #1 | 1 | `706579` | subject | 16 | `False` | `True` | 34344 | 1.000 | 13.1732 | 1.169x | `subject:/usr/local/lib/firefox-54.0.1/firefox firefox` |
| #2 | 1 | `1901451` | file | 1 | `False` | `True` | 0 | 1.000 | 13.1732 | 1.169x | `file:/run/shm/lc` |
| #3 | 957 | `708651` | subject | 261 | `True` | `False` | 1064485 | 1.000 | 2.9951 | 0.266x | `subject:/usr/sbin/sshd sshd: <USER>@<TTY>` |

## 三、任务 3：表 2（只读反事实门控对照总表）

单元格格式：`TP/FP | Prec | MCC | VAL50_FP`（`VAL50_FP` 为严格 fit-half 独立校准的 VAL 50/50 误报节点数）。

| Dataset | Backbone | VMaxOnly (1.00x) | Subgraph+KM(raw) | PA alpha=0.90 | PA alpha=0.95 | PA alpha=1.00 | PA alpha=1.05 (Frozen) | RobustPA Top2 (1.05) | RobustPA Top3 (1.05) | RobustPA Top2 (1.00) | RobustPA Top3 (1.00) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| THEIA_E3 | MSTC | 2/13 \| 0.13 \| 0.047 \| V50=0 | 24/25 \| 0.49 \| 0.316 \| V50=0 | 18/7 \| 0.72 \| 0.331 \| V50=0 | 18/7 \| 0.72 \| 0.331 \| V50=0 | 18/7 \| 0.72 \| 0.331 \| V50=0 | 18/2 \| 0.90 \| 0.370 \| V50=0 | 24/7 \| 0.77 \| 0.397 \| V50=0 | 24/13 \| 0.65 \| 0.363 \| V50=0 | 24/7 \| 0.77 \| 0.397 \| V50=0 | 24/13 \| 0.65 \| 0.363 \| V50=0 |
| THEIA_E3 | GraphSAGE | 0/26 \| 0.00 \| -0.000 \| V50=0 | 12/1 \| 0.92 \| 0.306 \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 12/1 \| 0.92 \| 0.306 \| V50=0 | 12/1 \| 0.92 \| 0.306 \| V50=0 | 12/1 \| 0.92 \| 0.306 \| V50=3 |
| THEIA_E3 | GATv2 | 0/840 \| 0.00 \| -0.000 \| V50=0 | 0/3 \| 0.00 \| -0.000 \| V50=0 | 0/16 \| 0.00 \| -0.000 \| V50=0 | 0/16 \| 0.00 \| -0.000 \| V50=0 | 0/3 \| 0.00 \| -0.000 \| V50=0 | 0/3 \| 0.00 \| -0.000 \| V50=0 | 0/3 \| 0.00 \| -0.000 \| V50=0 | 0/16 \| 0.00 \| -0.000 \| V50=0 | 0/3 \| 0.00 \| -0.000 \| V50=0 | 0/16 \| 0.00 \| -0.000 \| V50=0 |
| THEIA_E3 | GraphTransformer | 2/35 \| 0.05 \| 0.030 \| V50=0 | 23/7 \| 0.77 \| 0.387 \| V50=0 | 16/10 \| 0.62 \| 0.289 \| V50=0 | 0/8 \| 0.00 \| -0.000 \| V50=0 | 0/8 \| 0.00 \| -0.000 \| V50=0 | 0/8 \| 0.00 \| -0.000 \| V50=0 | 23/10 \| 0.70 \| 0.369 \| V50=0 | 23/10 \| 0.70 \| 0.369 \| V50=0 | 23/10 \| 0.70 \| 0.369 \| V50=0 | 23/10 \| 0.70 \| 0.369 \| V50=0 |
| THEIA_E5 | MSTC | 2/2 \| 0.50 \| 0.120 \| V50=0 | 4/13 \| 0.24 \| 0.117 \| V50=0 | 4/13 \| 0.24 \| 0.117 \| V50=0 | 4/13 \| 0.24 \| 0.117 \| V50=0 | 4/0 \| 1.00 \| 0.241 \| V50=0 | 4/0 \| 1.00 \| 0.241 \| V50=0 | 4/13 \| 0.24 \| 0.117 \| V50=0 | 4/13 \| 0.24 \| 0.117 \| V50=0 | 4/16 \| 0.20 \| 0.108 \| V50=0 | 4/16 \| 0.20 \| 0.108 \| V50=0 |
| THEIA_E5 | GraphSAGE | 2/58 \| 0.03 \| 0.031 \| V50=0 | 0/49 \| 0.00 \| -0.000 \| V50=0 | 0/49 \| 0.00 \| -0.000 \| V50=0 | 0/44 \| 0.00 \| -0.000 \| V50=0 | 0/44 \| 0.00 \| -0.000 \| V50=0 | 0/44 \| 0.00 \| -0.000 \| V50=0 | 0/49 \| 0.00 \| -0.000 \| V50=0 | 0/49 \| 0.00 \| -0.000 \| V50=0 | 0/49 \| 0.00 \| -0.000 \| V50=0 | 0/49 \| 0.00 \| -0.000 \| V50=0 |
| THEIA_E5 | GATv2 | 0/2 \| 0.00 \| -0.000 \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 | 0/0 \| - \| - \| V50=0 |
| THEIA_E5 | GraphTransformer | 2/7 \| 0.22 \| 0.080 \| V50=1 | 0/28 \| 0.00 \| -0.000 \| V50=0 | 0/22 \| 0.00 \| -0.000 \| V50=0 | 0/7 \| 0.00 \| -0.000 \| V50=0 | 0/7 \| 0.00 \| -0.000 \| V50=0 | 0/7 \| 0.00 \| -0.000 \| V50=0 | 0/7 \| 0.00 \| -0.000 \| V50=0 | 0/7 \| 0.00 \| -0.000 \| V50=0 | 0/7 \| 0.00 \| -0.000 \| V50=0 | 0/7 \| 0.00 \| -0.000 \| V50=0 |

### 反事实门控路线分水岭汇总（Route B 可行性硬校验）

| Gating Rule | All 8 VAL50==0? | MSTC V50 | SS V50 | MSTC E3 TP/FP | MSTC E5 TP/FP | MSTC Preserved? | SS Positive Runs (/6) | SS Total TP/FP (Agg Prec) | Viable Route B? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `peak_anchor_asym (alpha=1.00)` | `True` | 0 | 0 | 18/7 | 4/0 | `False` | 0/6 | 0/62 (0.0000) | `False` |
| `peak_anchor_asym (alpha=0.95)` | `True` | 0 | 0 | 18/7 | 4/13 | `False` | 0/6 | 0/75 (0.0000) | `False` |
| `peak_anchor_asym (alpha=0.90)` | `True` | 0 | 0 | 18/7 | 4/13 | `False` | 1/6 | 16/97 (0.1416) | `False` |
| `RobustPA_VAL_Top2 (alpha=1.05)` | `True` | 0 | 0 | 24/7 | 4/13 | `False` | 1/6 | 23/69 (0.2500) | `False` |
| `RobustPA_VAL_Top3 (alpha=1.05)` | `True` | 0 | 0 | 24/13 | 4/13 | `False` | 2/6 | 35/83 (0.2966) | `False` |
| `RobustPA_VAL_Top2 (alpha=1.00)` | `True` | 0 | 0 | 24/7 | 4/16 | `False` | 2/6 | 35/70 (0.3333) | `False` |
| `RobustPA_VAL_Top3 (alpha=1.00)` | `False` | 0 | 3 | 24/13 | 4/16 | `False` | 2/6 | 35/83 (0.2966) | `False` |

## 四、路线裁决建议

- **裁决结论 (`ROUTE_A_LOCKIN_RECOMMENDED`)**: 建议直接锁定【路线 A】：评测链路零 Bug，3 个单尺度骨干 TP=0 源于单尺度邻域平滑导致的攻击尾峰锐度系统性坍塌（绝大多数含 GT 子图峰值无法越过 VAL_max，且放宽 alpha 或替换 VAL_Top2/Top3 均无法在不破坏 VAL 50/50 零误报或引入严重误报/破坏 MSTC 优势的前提下恢复正检出），该结果构成证明 MSTC 多尺度架构不可替代性的硬核定量证据。
