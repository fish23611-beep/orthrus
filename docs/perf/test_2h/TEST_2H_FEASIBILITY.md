# E5 两小时可行性与正式运行门禁

**性能条件 `TARGET_NOT_MET`；完整7200秒验收 `NOT_YET_VERIFIED`。**

|项目|实测/口径|
|---|---|
|原E5 TEST吞吐|任务/原日志约706 events/s|
|优化后早段冷/热|2362.474 / 2445.992 events/s|
|优化后晚段冷/热|3900.583 / 5467.154 events/s|
|同窗口冷实际加速|1.800倍|
|完整TRAIN+VAL replay|139.517秒，16,351,122事件|
|初始化合计|270.135秒（包含上述replay与缓存/校准器加载）|
|有界TEST实测|99.653秒 / 235,427事件；晚段21.160秒 / 82,536事件|
|E5全量评分耗时|未实测；下述外推不能验收|
|E5完整后处理耗时|未实测；预算900秒，不能当作实测|
|进入完整正式验收性能条件|未通过；不得以此结果启动正式验收|
|完整7200秒验收|NOT_YET_VERIFIED|

仅作容量规划的外推：早/晚样本按事件数和实际wall加权吞吐2631.868 events/s；14,605,144/该吞吐=5549.345秒；加实测早段初始化270.135秒与假设后处理预算900秒，总计**6719.480秒**，低于7200秒上限480.520秒。后处理0～900秒时为5819.480～6719.480秒。该区间不是统计置信区间或最坏情况保证；样本只占全量事件2.177%，175窗口分布、极大568,543事件窗口、OS真冷I/O、完整CSV/指标/输入最终SHA尚未全量覆盖。总预测即使低于7200，也不等于通过预算门槛；预测评分相对5400秒预算差149.345秒，完整目标仍只可标记NOT_YET_VERIFIED。

持续3000 events/s对应全部评分约4868.381秒（普通512事件批约170.667ms）。全部代表块按真实事件数/评分wall加权，冷/热为2631.868/2855.609 events/s；Gate2使用二者较低值2631.868，距3000需1.140倍。最弱单块为2362.474，单列负载差异，不擅自要求每个窗口均达3000。慢批候选精确哈希仍是主要差距，进一步降低CPU/GPU传输或改CSV不能单独抹平它；后续GPU整数哈希/精确Top-K需要新的独立正确性与因果事务验证，不能以换近似采样来达标。

正式方案已提供：`scripts/launch_e5_test_optimized.py`，只支持E5-B Seed0，使用新目录，复用冻结校准/阈值及原完整worker审计；从Python child Popen前计时到最终SHA256/结果及状态持久化，启动/导入/checkpoint/重放/收集/I/O/指标均在内。预留1秒末尾receipt写入余量，记录原始elapsed与保守runtime；只有保守runtime<7200才可PASS，否则TARGET_NOT_MET。正式使用前仍应检查文件系统最终写入延迟是否落在余量内。

当前qualification为`TARGET_NOT_MET`；`--prepare`会拒绝未达标资格，不会创建/启动正式输出。用户未来授权也不替代性能门禁。本轮未调用prepare/start/worker/wrapper正式路径。

## 运行与安全回滚（全部命令环境为u4090）

本轮监控证据：`tail -f /mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/<job>/worker.log`，`cat /mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/<job>/exit_code`，`cat /mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/<job>/worker_pid`，`nvidia-smi -i 1`。每个job保存command.json、监督/worker PID与退出状态；matrix_status.json保存队列状态。

未来只有资格PASS、用户审阅并授权后，才执行（当前禁止启动）：

```bash
# u4090 / bash
cd /home/yby/mstc/code/orthrus-e5-test-2h-20261117
/home/yby/mstc/envs/mstc-pids/bin/python scripts/launch_e5_test_optimized.py --prepare --output /mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_perf2h_v2 --qualification /mnt/datadisk/yby/mstc/artifacts/test_performance_20261117/qualification.json
# 仅在用户后续明确授权后：
/home/yby/mstc/envs/mstc-pids/bin/python scripts/launch_e5_test_optimized.py --start-authorized-full-e5-seed0 --output /mnt/datadisk/yby/mstc/artifacts/stage3_20261116/E5_TEST_B_seed0_perf2h_v2
```

默认调用不带正式授权开关会拒绝。launcher检测GPU1占用、RAM/磁盘、清洁Git与逐文件封存、资格Git/模型/校准器，写入新路径；后台nohup、worker/监督PID、日志、退出码、最终SHA/coverage/状态持久化。原中断目录永不复用。

回滚不需改原树：停止采用此分支即可。若后续新正式运行需安全终止，先核对新输出launcher/worker_pid在/proc的cmdline确实指向本树及新输出，再仅对该worker发送SIGTERM，让监督器持久化失败状态；保留全部输出/日志。诊断回退可在新job使用`run_test_2h_job.py --job <新路径> --windows 3 --golden`，固定团队关闭、24GiB缓存上限、8线程；这仍是有界benchmark，不会复活已中断正式运行。任何正式重跑必须另行授权且使用新输出。不得终止其他用户进程或删除原始结果。


性能条件：`TARGET_NOT_MET`。完整 7200 秒验收：`NOT_YET_VERIFIED`。本轮没有运行 Gate 3、没有运行 Seed 1/2。

证据目录：`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117`。代码提交：`8c6cdeda96f6adfc162ecbd7ccf5f0d0039e394b`，分支 `perf/e5-test-2h-20261117`，工作树 `/home/yby/mstc/code/orthrus-e5-test-2h-20261117`。最终运行策略为16个整数排名线程，固定团队开启；全部浮点后端保持冻结配置。所有基准通过 nohup 监督进程后台执行，日志、PID、命令和退出码保留；原正式结果与冻结树只读。
