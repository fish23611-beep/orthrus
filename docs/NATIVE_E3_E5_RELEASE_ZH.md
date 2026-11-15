# E3-B / E5-B 原生采样器最终交付入口

本分支以 E3 `268c554` 为共享实现唯一来源，整合 E5 `e85e469` 的诊断证据。
原生采样器的 Python/C++ 源码没有另行修改；默认仍为 Python，正式原生运行显式设置
`MSTC_RCD_SAMPLER_BACKEND=native`。仅使用正式 Python 3.10 环境的扩展。

本轮只执行有界验证和准备，不停止正式 E3，也不启动正式 E3/E5。
最终实测、时间比较、SHA 清单和 PASS/FAIL 位于
`/home/yby/mstc/code/orthrus/artifacts/native_final_20261115/最终验收报告.md`。

## 迁移入口

原 `--resume-run` 按完整合同严格相等恢复。新的 `--migration-receipt` 在此之外提供
显式迁移合同，不修改旧合同，不伪造 Git SHA，也不改变配置 hash。

`native_migration.py` 校验原合同的每个代码 hash 确实来自 `2195f9e`，只允许共享原生采样器、
迁移校验器及必要的 launcher/恢复检查发生变化。完整数据身份、初始化张量、训练顺序、
所有配置和六轮预算必须仍逐项完全一致。收据绑定新合同、新 Git、C++ 源码、加载的
`.so`、构建记录、所有只读 checkpoint 和全部旧 VAL 记录。新增 `--expected-contract-sha256`
在实际正式 launcher 构建完合同后再次校验，E3/E5 都适用。

`train_model` 加载完整模型、Adam 和 Python/NumPy/Torch CPU/CUDA RNG，从最后一个完整
Epoch 的下一轮开始，保留每轮 reset 和 VAL 前完整 TRAIN replay。没有完整 Epoch 收据
就不消费孤立 checkpoint。manifest 保留迁移前后所有 VAL 记录，按六轮全局最小
VAL joint loss 选择 B，平局取最早 Epoch。旧 checkpoint 的推理加载路径不变。

## 准备及执行

正式 Python 固定为 `/home/yby/mstc/envs/mstc-pids/bin/python`。
`prepare_native_release.py` 在 CPU 公共锁下准备新的独立目录；E3 复制全部已有有效 Epoch
checkpoint、原始合同和 manifest，逐一校验源/副本 SHA，并将副本设为只读。
另写可溯源的迁移 manifest，其 checkpoint 路径映射到受保护副本。
E5 保留原退出 143 的目录，独立准备从 Epoch 1 开始的六轮运行。
保护目录放在支持 chmod 的本地文件系统；`--formal-root` 可独立指定数据盘正式输出。

`run_native_release.py --plan PLAN` 默认只读预检。正式操作分别为
`--action stop-old` 和 `--action launch`，必须在用户最终确认后执行；两者都要求
与当前计划 SHA 绑定的 `acceptance.json=PASS`，并复核全部证据 hash。

E3 的停止操作只向符合当前用户、完整命令、数据集和原产物路径的正式 Python 发送
SIGTERM，等候原 wrapper 落盘真实退出码；不自动发送 SIGKILL。若旧进程仍存活，
替代 launcher 拒绝启动。GPU 启动继续使用原有 per-GPU 锁、占用、可用显存和磁盘检查。
若原运行已经完成更新 Epoch，旧计划立即拒绝停止/启动，必须保护并验证最新 checkpoint。
若已完成六轮，准备工具拒绝再次训练。

正式启动复用 `nohup setsid ... &` 的 launcher，保留 wrapper/Python PID、日志、真实
退出码、checkpoint 与状态；额外监控器每分钟记录 GPU/CPU、TRAIN/VAL 进度和事件吞吐，
出现异常只记录告警，不自动开启第二个训练进程。

## 回退

任何严格校验失败都保持旧任务原样。新任务异常时先保留全部日志和完成 Epoch，
禁止自动重训或重新初始化 Adam/RNG。Python 回退可使用未修改的冻结工作树
`/home/yby/mstc/code/orthrus-ab-fast`、新的独立产物目录及受保护的原合同/manifest，
通过原 `--resume-run` 入口恢复；执行前复核最新完整 checkpoint 和 GPU 空闲，另获用户确认。
E3-A/E5-A 不在本任务的写入或执行范围内。

## 验证边界

E3 的真实完整 Epoch checkpoint 连续 16 批差分与 E5 受控序列化分别报告。
E5 的短前缀构造 checkpoint 不代表真实已完成 Epoch。GPU 性能测量与严格 trace
分开执行，后者的审计、序列化和 GC 成本不能用于宣传加速。
已有 CPU 候选全集/Digest 审计按相同源码复用；新构建二进制另有严格 CUDA/原生单元验证。
E5 Late 的任何退化都保留，不等权平均阶段倍率，不用短片段外推完整 Epoch 加速。
所有验证均不读取 TEST 或 Ground Truth 标签。
