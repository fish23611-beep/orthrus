# TEST 严格等价验证

冻结 Golden：`e1620245ece27cf0f2edf0cc9873d13068123498`；训练发布：`44cea4c0731e2ed1468fa84b2edf18e22b4ce298`。

checkpoint SHA256：`c437040560345f54bfb7c40004a230a7f565a559117159636d9f98a9b7aadda8`。

正式阈值：`7.4787770767369395`。冻结清单与文件实算的校准器 SHA256：`7f0447ae117acc620cbf5f487ba587f6bd347a569b0486d1c0437a392dee6595`。附件中的校准器字符串仅 59 位，缺少 5 个字符；本轮没有替换文件或重新拟合，使用现有冻结清单的完整 64 位值。后续正式授权应以该实算身份为准。

环境：u4090，物理 GPU 1 / worker `cuda:0`，RTX 4090；Python `/home/yby/mstc/envs/mstc-pids/bin/python`。batch=512、原浮点精度、微批/窗口边界、三尺度邻居预算、因果查询后提交、Type-only 正式分数、VAL LOO、src/dst Top-5（自环重复计端点）、q=.999 和全部评估宇宙均保持不变。

Gate1真实GPU：Golden与稠密缓存8线程均12,288事件，完整原字段CSV SHA256一致：`46ac6996201d2689a4c6495f115f99738df9cfd86628c2180b7a28b24efd35f6`；Top-5摘要及邻居/事件ID/时间/方向/计数五组最终历史SHA256一致。16线程及固定团队的真实候选ID/mask/feature/reason摘要严格一致，具体三上下文见fixed_team_probe，线程改变只改变精确全序Top-K的分片。

Gate2真实GPU：早段完整235,427事件 / 461原始微批，Golden、缓存16线程、最终候选的CSV逐字节完全一致：`4d30d1f21d6174150b487a6fc8140425f45efb858743c8bbaa93422a273d16a6`。因此事件ID/顺序、时间、raw Type score、全部RCD诊断字段、calibrated score与原格式均精确一致；并比较Top-5摘要及完整五组历史数组SHA。各冷/热CSV也逐字节一致。不是仅用混淆矩阵判等。

CPU回归显式比较E3/E5所有静态读取字段、重复/乱序ID、返回值所有权、未来缺口/越界、normal→TEST缓存隔离、文件身份变化、内容损坏拒绝；同一权重比较全部事件记录、候选索引/特征、所有三尺度邻居索引/掩码、全部历史状态、参数不变、score+commit与完整prefix replay。LOO正常参考与Top-5端点重复语义保持。原生差分覆盖1/4/8/16线程、可见性、排除、自环相关端点、事务回滚及审核callback枚举顺序。`303 passed, 1 skipped, 2 warnings in 48.78s；启动器最终 10 passed in 0.34s；原CPU套件中唯一条件跳过的CUDA采样器已单独补跑 1 passed in 0.80s`。

E3已有正式结果：只读验证原result_sha256清单，重算全部4,977,126保存事件的src/dst Top-5，逐节点精确对比699,295节点分数/阈值预测，重新计算原指标并完全一致；耗时44.034秒。没有把它表述为一次新的全量E3模型推理，新增实现全量E3 forward未重跑。E3/E5合成真实格式链路均有分数/索引精确差分。

E5全量覆盖协议：原source.open_test仍固定175窗口、14,605,144事件、28,609微批；所有bench source.nodes使用完整宇宙，缩短的只有获准的Gate1/2目标评分范围。正式新launcher仍调用原worker的独立全事件顺序/Top-5/阈值/节点宇宙/指标复算及最终原始输入SHA审计；未执行全量，因此不能声称这些运行时覆盖断言本轮已全量通过。TEST标签在性能benchmark/probe中由audit hook禁止打开；E3指标检查是独立结果复核，不向优化选择提供标签/指标，线程策略只由运行时间和严格输出差分选择。

Gate1/2：`PASS`（上述已测范围的严格等价），完整E5：`NOT_YET_VERIFIED`。无浮点容差放宽、无模型/精度/batch/阈值改动。
