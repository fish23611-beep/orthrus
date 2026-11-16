# MSTC-RCD E3-B 正式发布与训练进展报告

生成时间：2026-11-16T14:06:01.905575+08:00（北京时间）。状态：**COMPLETED**。本报告只读取实际进程、正式 manifest 和发布回执。

## 1. 发布与训练合同

正式工作树：`/home/yby/mstc/code/orthrus-stage2-e3-release-20261116`；分支 `release/e3-stage2-20261116`；发布提交 `770a748df4406e007b8fd3c85172dbfd849a8bc9`。
新发布目录：`/home/yby/mstc/code/orthrus/artifacts/stage3_20261116/E3_release_v3`；plan 文件 SHA256：`1ff95e52c52b70624d2cb73ba4fb315b68f1a2817dc48d7c1cc7448d57575fbf`；目标合同语义 SHA256：`870d8c06794ff4a7cf16d6c5e73d10ba3de583bfb8fc02e45638e0994704bdd0`。
Model B / Seed0 / 六轮 / Batch512 / 邻居 [8,8,8] / K4 / Ltype+0.1 Lrcd / 原 Adam、学习率、精度和选模规则不变。Checkpoint 配置 hash：`aec374f7b1733c93f613533aa919f8c34f1b254af23dea857847a9fce43394c6`。

启动器强制 native sampler、catalogue=1、8 sampler 线程、native exact rows、CUBLAS=:4096:8、Torch/BLAS 单线程、pipeline=0。E3 不加载任何第三阶段 E5 改动。

## 2. 来源与兼容性

最新历史合法边界为 Epoch2，SHA256 `3efe184a3ed05b621acde508c6a481d958c4fbefd54d0633fd044d15ddad69a6`。旧正式输出与受保护副本均未发现更新的完整 B Epoch；旧正式进程已退出。
本次真实恢复覆盖早30/中4000/晚7000的10个完整批，以及测量 checkpoint 保存/重载后3批：2,944 张量比较，参数、全部梯度、Adam、Python/NumPy/Torch CPU/CUDA RNG 逐字节一致。Reset 后按真实前缀重建历史；VAL 前完整 TRAIN Replay 没有跳过事件。
新原生调用验收：catalogue_select=430、project_rows=12、accumulate_rows=12、legacy select=0。两个扩展均由当前发布源码实际构建，并校验源码、build 收据和加载二进制 SHA。发布回归34 PASS/1 SKIP。

Epoch1/2完整 VAL 行保持原样并入新 manifest，全部 checkpoint ref 校验且按原 earliest-on-ties 规则选模。Epoch3 实际保存后另验44个模型张量、44组 Adam 状态、完整 RNG 与相同 model identity/config。

## 3. 新迁移与验收

迁移收据：`/home/yby/mstc/code/orthrus/artifacts/stage3_20261116/E3_release_v3/migration_receipt.json`（SHA256 `fc964a932604be208b284bf6562b6157b60c8aba9b2c9b6f295e559816c26f86`）。验收：`/home/yby/mstc/code/orthrus/artifacts/stage3_20261116/E3_release_v3/acceptance.json`，状态 PASS。没有复用旧迁移收据，没有关闭来源校验。新增数值路径严格绑定 ee7231a；target Git、全部 tracked 文件与两个扩展的身份在启动前再次检查。
保留失败记录：数据盘不支持 chmod，首次准备失败后将受保护副本放在 NVMe，正式输出仍放数据盘；首次正式入口在训练前因缺标签目录退出1，保留 E3_formal 日志。修复为显式 normal-only 配置入口并拒绝 TEST 后，重新生成 V3 合同，在 E3_formal_v2 启动。另修复了独立检查器导入 ATen 共享库的顺序。所有旧目录保留。

## 4. 当前正式状态

实际 Python PID：`1304917`；wrapper PID：`1304914`；启动回执：`2026-11-16T02:07:37Z`（UTC）。物理 GPU0，内部 cuda:0。
最新阶段：Epoch `6` / `TRAIN_VAL_COMPLETE`；状态更新时间 `2026-11-16T06:01:47.820432+00:00`。退出码：`0`。
六轮正式记录完整。status中的Batch8000为最后一次每100批采样；完整manifest逐轮确认8045批/4,063,357 TRAIN事件，不能据该残留采样字段推断未完成。
最新完整 checkpoint：`/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_formal_v2/THEIA_E3/seed_0/B/epoch_006/checkpoint.pt`；SHA256 `3577fefcf78fd03ac4e4bd82df3b531f6553e33b4bfe9392b55cea8a507bb92e`。

## 5. 完整 Epoch 实测

| Epoch | TRAIN s | VAL s | Replay s | Checkpoint+SHA s | 总 s | VAL joint loss |
|---|---|---|---|---|---|---|
| 3 | 3352.62 | 149.42 | 40.15 | 0.0369 | 3542.24 | 0.788762491 |
| 4 | 3338.66 | 145.28 | 40.29 | 0.0387 | 3524.28 | 0.759018232 |
| 5 | 3296.28 | 146.37 | 37.84 | 0.4659 | 3481.11 | 0.750627503 |
| 6 | 3310.96 | 143.38 | 38.22 | 2.5875 | 3495.40 | 0.748662621 |

每轮完整4,063,357 TRAIN事件/8045批、257,199 VAL事件/516批。历史Epoch1/2总耗时已为19.00小时，不能把历史混合版本六轮实验整体宣称为六小时。

## 6. 性能、资源与 ETA

第二阶段单轮条件估算约3434.93秒；Epoch3实测3542.24秒，约慢3.1%。TRAIN3352.62 vs估算3244.98，VAL149.42 vs完整旧实测148.84，Replay40.15 vs36.11。E5同期共享CPU/内存，另有有限CPU审计；GPU各自独占计算设备。分层短窗口与完整轮负载差异、启动缓存与线程竞争均可能贡献偏差，未终止正式训练做反事实消融，不能精确归因。
按已完成新版 Epoch 均值外推六轮：**5.85小时（预测）**。这是新版本从零六轮的条件外推，尚未完成该口径的整段实测；不能据此宣布六小时达标。最初剩余四轮3.8小时也只是条件预测。
实时资源记录在 `/mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_formal_v2/THEIA_E3/launcher/resource_monitor.jsonl`；其中events/s来自相邻100批进度更新，CPU来自ps，GPU为整卡采样，不能当作整轮进程SM均值。独立资源快照保留在交付证据；没有OOM、NaN/Inf错误或自动降低预算。

## 7. 监控与未完成事项

```bash
tail -f /mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_formal_v2/THEIA_E3/launcher/training.log
cat /mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_formal_v2/THEIA_E3/seed_0/status.json
cat /mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E3_formal_v2/THEIA_E3/launcher/exit_code
ps -p 1304917 -o pid,ppid,etime,time,pcpu,rss,args
nvidia-smi pmon -i 0 -s um -c 5
```

正式六轮已完成，需以最终 manifest 和退出回执为准。后续继续保留每轮 TRAIN/VAL/Replay/checkpoint 分项耗时和实际选择记录。E5 六轮与Seed1/2均未启动。

## 8. 交付时只读正式审计

最新已审计完整Epoch：6，审计状态PASS。全部发布tracked文件、两个扩展和构建回执SHA未变；各完整checkpoint包含44个模型张量、44组Adam状态、完整RNG字段且有限，配置与model identity一致。原Epoch1/2行保持原样，三种选择均验证最小指标及最早平局规则。证据：reports/stage3/evidence/e3_formal_audit.json。

本次恢复Epoch3起的已完成epoch总计3.90小时；混合历史版本所有已完成epoch累计22.90小时。两者均为manifest分项总和，包含Replay/VAL/checkpoint；后台进程wall另由started_at/finished_at计算，包含启动恢复开销。

正式剩余四轮目标已完成。含旧版本Epoch1/2的完整Seed0六轮累计22.90小时，超过六小时；新版本从零六轮约5.85小时仅为外推，未以该口径正式实测。

正式后台wrapper实际wall=14051.00秒（3.90小时），started=2026-11-16T02:07:37Z，finished=2026-11-16T06:01:48Z；包括本次启动恢复开销。最终选模见e3_formal_audit.json的selection，未以最后Epoch无条件替代最优VAL。

完整采样235次，最后ps累计CPU=279.00%（100%=1核），采样峰值RSS=7.95GiB，整卡显存峰值=11667.00MiB。整卡Util采样均值10.44%，不作为本进程SM均值。各完整TRAIN吞吐为事件总数/完整TRAIN秒数：Epoch3=1211.99events/s, Epoch4=1217.06events/s, Epoch5=1232.71events/s, Epoch6=1227.25events/s。
