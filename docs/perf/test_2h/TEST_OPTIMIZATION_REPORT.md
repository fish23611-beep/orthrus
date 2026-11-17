# TEST 优化实测报告

性能条件：`TARGET_NOT_MET`。完整 7200 秒验收：`NOT_YET_VERIFIED`。本轮没有运行 Gate 3、没有运行 Seed 1/2。

证据目录：`/mnt/datadisk/yby/mstc/artifacts/test_performance_20261117`。代码提交：`8c6cdeda96f6adfc162ecbd7ccf5f0d0039e394b`，分支 `perf/e5-test-2h-20261117`，工作树 `/home/yby/mstc/code/orthrus-e5-test-2h-20261117`。最终运行策略为16个整数排名线程，固定团队开启；全部浮点后端保持冻结配置。所有基准通过 nohup 监督进程后台执行，日志、PID、命令和退出码保留；原正式结果与冻结树只读。

冻结 Golden：`e1620245ece27cf0f2edf0cc9873d13068123498`；训练发布：`44cea4c0731e2ed1468fa84b2edf18e22b4ce298`。

checkpoint SHA256：`c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8`。

正式阈值：`7.4787770767369395`。冻结清单与文件实算的校准器 SHA256：`7f0447ae117acc620cbf5f487ba587f6bd347a569b0486d1c0437a392dee6595`。附件中的校准器字符串仅 59 位，缺少 5 个字符；本轮没有替换文件或重新拟合，使用现有冻结清单的完整 64 位值。后续正式授权应以该实算身份为准。

环境：u4090，物理 GPU 1 / worker `cuda:0`，RTX 4090；Python `/home/yby/mstc/envs/mstc-pids/bin/python`。batch=512、原浮点精度、微批/窗口边界、三尺度邻居预算、因果查询后提交、Type-only 正式分数、VAL LOO、src/dst Top-5（自环重复计端点）、q=.999 和全部评估宇宙均保持不变。

|样本/实现|事件|原始微批|冷评分秒|冷 events/s|热评分秒|热 events/s|
|---|---:|---:|---:|---:|---:|---:|
|Golden，同窗口|235,427|461|179.357|1,312.614|未测|未测|
|缓存+16线程，第一轮|235,427|461|127.035|1,853.252|124.177|1,895.901|
|最终候选，早段|235,427|461|99.653|2,362.474|96.250|2,445.992|
|最终候选，晚段|82,536|163|21.160|3,900.583|15.097|5,467.154|


同窗口、同事件、同checkpoint的冷评分实际加速：**1.800倍**。相对用户提供的历史706 events/s，早段最终候选为3.346倍；后者跨采样范围，不能称为全量E5实测加速。原706及优化后上述吞吐均明确保留，未把forward吞吐当端到端评分。

|块/窗口|事件|秒|events/s|
|---|---:|---:|---:|
|早段冷/0|146,467|82.466|1776.094|
|早段冷/1|38,903|8.762|4440.183|
|早段冷/2|50,057|8.425|5941.287|
|晚段冷/113|16,935|9.989|1695.438|
|晚段冷/114|52,430|9.131|5742.160|
|晚段冷/115|13,171|2.040|6455.072|


最终早段初始化 270.135秒，含TRAIN+VAL replay 139.517秒、诊断tracker replay 37.158秒、静态缓存构建/内容校验 52.491秒、校准器反序列化 25.613秒。late额外前缀重放 9,646,739事件 / 102.160秒，是benchmark起始上下文恢复成本，不能冒充正式流程必需的重复重放。

本轮相关回归：`303 passed, 1 skipped, 2 warnings in 48.78s；启动器最终 10 passed in 0.34s；原CPU套件中唯一条件跳过的CUDA采样器已单独补跑 1 passed in 0.80s`。部分早期工具启动/测试失败已保留并修复：工作树GT只读路径初始化、压缩历史表审计接口、新增测试的features字典序列化及原有分支白名单。本轮自建v2工具在评分前以-15停止并重启，原正式E5的-15证据从未修改。初始profile数据含插桩，未拿其wall比值作为最终加速。

实施文件：paired_data.py（缓存身份/完整性）、native_sampler.py与native/rcd_native.cpp（独立可选整数线程团队）、build_e3b_native_sampler.py（隔离构建）；新增bounded benchmark/监督队列、原始E3结果复核、正式新输出launcher、精确回归、报告生成脚本。tests/test_mstc_rcd.py仅增加本隔离分支合法名称，原不可变提交断言保留。默认冻结动态库未覆盖，固定团队库以独立路径/构建清单隔离。完整文件清单用 `git diff --name-status e1620245ece27cf0f2edf0cc9873d13068123498 HEAD`。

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
