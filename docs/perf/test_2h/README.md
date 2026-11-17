# E3/E5 TEST 性能专项交付

性能门槛 `TARGET_NOT_MET`；完整7200秒验收 `NOT_YET_VERIFIED`。没有启动全量正式TEST或Seed1/2。

代表性6窗口317,963事件：冷2631.868、热2855.609 events/s。早段同窗口1312.614→2362.474 events/s，1.800倍；完整CSV、Top-5和历史状态严格一致。

- [原始基线与六窗口代表性](TEST_PERFORMANCE_BASELINE.md)
- [Profiler热点与逐批延迟](TEST_HOTSPOT_AUDIT.md)
- [三轮优化及候选收益](TEST_OPTIMIZATION_PLAN.md)
- [实施与前后对照](TEST_OPTIMIZATION_REPORT.md)
- [严格等价及E3保存结果复核](TEST_EQUIVALENCE_REPORT.md)
- [两小时外推、门禁、启动与回滚](TEST_2H_FEASIBILITY.md)

- [完整改动清单](CHANGESET.txt)
- [结构化结果](RESULTS.json)
- 正式启动脚本：`scripts/launch_e5_test_optimized.py`。当前资格不达标，prepare会拒绝；没有调用正式启动路径。

代码分支 `perf/e5-test-2h-20261117`；工作树 `/home/yby/mstc/code/orthrus-e5-test-2h-20261117`。实现提交记录在RESULTS.json；最终交付HEAD另见证据目录delivery_git.json。

证据归档 `/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117`，原临时证据仍保留；临时工作树路径保留链接。归档文件内容逐SHA256验证，卷不支持的Unix时间元数据记录在archive_manifest.json。

|成功完成的后台验证|worker PID（历史记录）|退出码|日志|
|---|---:|---:|---|
|baseline_profile_v3|647355|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/baseline_profile_v3/worker.log`|
|dense_profile|667119|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/dense_profile/worker.log`|
|optimized_early|690273|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/optimized_early/worker.log`|
|fixed_team_probe|824742|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/fixed_team_probe/worker.log`|
|baseline_early|831483|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/baseline_early/worker.log`|
|optimized_fixed_early|872664|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/optimized_fixed_early/worker.log`|
|optimized_late|900898|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/optimized_late/worker.log`|
|thread32_probe|949478|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/thread32_probe/worker.log`|
|e3_saved_audit|947609|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/e3_saved_audit/worker.log`|
|regression_final|828620|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/regression_final/tests.log`|
|baseline_profile_final|972169|0|`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/baseline_profile_final/worker.log`|

这些PID均已结束；不能直接按历史PID发送信号，必须先核对/proc/cmdline。早期工具初始化及测试失败日志同样保留，最终结果未使用失败运行冒充成功。

复现隔离库构建（u4090）：

```bash
/home/yby/mstc/envs/mstc-pids/bin/python scripts/build_e3b_native_sampler.py --test-fixed-team
```

所有默认冻结.so仍为原副本。新库与构建清单位于`src/mstc/_test_fixed_team/`，二进制SHA记录于真实probe和归档构建回执。
