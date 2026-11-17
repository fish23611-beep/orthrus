# E5 第二轮性能优化实现与收益

基线 `e998634`；独立分支 `perf/e5-test-v2-20261117`；工作树 `/home/yby/mstc/code/orthrus-e5-test-v2-20261117`。优化代码首个提交 `e266f18`，最终交付提交以本报告随附 Git HEAD 为准。

## 改造

1. `inference_calibration.py`：从原冻结 pickle 建立 TEST 只读分布视图，释放完整 VAL reference、LOO identity 和分组索引。pickle 载入期间暂时关闭循环 GC，结束恢复原开关；不在整场评分中关闭 GC。按原层次参考分组执行 `searchsorted(side='left')`，保留原 Python 双精度除法和 `math.log`，不使用 NumPy log 替换数值。原校准器与 VAL LOO 路径不变。
2. `paired_data.nodes()`：64 MiB 上界的布尔ID标记表（每ID一字节） 生成同一排序节点宇宙，避免每个窗口对增长的节点集合重新 unique/sort；负 ID 或稀疏大 ID 回退原实现。
3. `evaluation_audit.py`：最终仍重读全部事件、独立重算 Top-5 和 proxy 输出，使用位置解析替代每行字典，用 int8/int8/float64 数组代替三个 Python 对象列表。数组数据为每事件 10 字节，14605144 条约 139.3 MiB；sklearn 仍可能分配排序工作区。
4. `PositionalDictWriter` 与 4 MiB 文件缓冲保留字段次序、CSV dialect、空值、布尔值与 Python float repr。正式事件和节点文件均完整保留；最终独立审计不删除。
5. 已评分/导出完成后清理 source parsed static history 与 mmap 引用，释放约 32.09 GiB dense Tensor；节点/事件指标、最终源文件哈希照常执行。该释放不发生在因果查询之前。
6. 缓存已计算的节点指标，消除 evaluate_profile 返回时重复的一次排序/指标计算，保留最终独立复核。
7. `evaluation_runtime.py`：窗口 wall、每 100/1000 batch、CPU 准备、历史 query/update、候选查询、forward、D2H/同步、校准、诊断/Top-5、CSV flush、导出、最终哈希均可计时；同时每 2 秒记录 RSS、CPU ticks、GC、GPU、磁盘、iowait 和 swap。修正 `finished_scoring_at`，新增真实评估结束时间字段。

没有改变模型、训练目标、score_raw、微批、浮点精度、candidate 排名函数、因果提交顺序、冻结 checkpoint/校准器/阈值、Top-5 定义或 TEST 标签边界。

## 已针对主热点实现的整数优化

原版实测候选查询占共同评分67.77%，HistoryStore.query仅0.44%。独立 `_test_rotate` TEST 二进制将32/24/16位旋转改用等价字节 shuffle，并对短消息中可证明为零的尾部消息字做编译常量折叠；完整12轮 Blake2b、输入字节、摘要字节序、Top-K comparator、因果可见性和事务提交都不变。长消息保留原fallback，原三个正式native二进制和旧fixed-team二进制未覆盖。

隔离原型交替6次：原0.206853秒、新0.146695秒，局部查询1.410倍；96组不同池规模、线程、前缀对照全等，另有全量摘要/hashlib、带符号64位ID、27/28边界及事务测试。真实流水线 native 单项对照见 `summary.json.native_actual_pipeline_ablation`：`{'events': 688257, 'control_seconds': 669.0270870290697, 'rotate_seconds': 542.8955431361683, 'speedup': 1.2323311463643114}`。最终同批次评分收益仍以整条流水线为准，不把这个局部倍数叫做完整评估加速。

显式构建命令：`/home/yby/mstc/envs/mstc-pids/bin/python scripts/build_e3b_native_sampler.py --test-rotate-shuffle`。当前工作树已完成构建，manifest保存在本轮证据目录。

## 实测收益与成本

| 项目 | 原版 | 新版 | 对照 |
|---|---:|---:|---|
| 共同真实评分/同步输出 | 526.320 秒 | 390.798 秒 | 1.347 倍，504,699 条同事件 |
| 校准独立消融 | 1.289 秒 | 1.037 秒 | 1.243 倍，200000 条同记录、两次重复 |
| CSV 独立审计及 proxy 导出 | 1.028 秒 | 0.702 秒 | 1.464 倍，200000 条，CSV/Top-5 hash exact |
| 节点宇宙 | 10.152 秒 | 0.134 秒 | 全源节点 ID 精确一致；执行顺序/cache 见 paired_report |
| 新版全量已保存事件审计 | — | 50.536 秒 | 14605144 条，含 proxy 导出和 Top-5 重算 |
| 新版全量节点复核 | — | 2.571 秒 | 节点分数、排名、指标全部 exact |
| 新版全量事件 proxy 指标 | — | 3.013 秒 | 与 Golden exact |
| 当前缓存条件的完整源 SHA256 | — | 26.513 秒 | 所有输入 exact |

线程等待策略的 controlled native 消融见 `wait_active`/`wait_passive`，排序 hash 相同，但未显示稳定独立收益；新资格文件记录已验证组合使用的 PASSIVE/0 和独立 SIMD 后端，启动器只按该文件选择，不改变未提供这些设置的旧资格文件。等待策略没有独立稳定收益，不能把组合变化都归于某一项。

缓存释放会释放已完成评分持有的Tensor；大缓冲减少写调用，但本轮92%窗口仍有CSV背压，不能证明它在所有负载上都改善wall。但没有各自独立的全量 wall A/B，不编造独立秒数。后续预测不把未经单独实测的收益叠加。

成本：需一次原 pickle 解码，峰值加载内存仍存在；保留约数百 MiB 冻结分布，bitmap 最多 64 MiB，CSV 缓冲数 MiB，事件审计数组约 139.3 MiB，加上指标排序工作区。没有增加后台评分队列、精度切换或新的启动资格门槛。

## 运行边界

本轮没有启动完整 E5 正式 TEST、Seed 1/2 或正式训练。所有中等规模测试通过 nohup + 独立 session 执行，保存监督/worker PID、日志、command、环境和真实 exit_code。旧结果及冻结产物只读保留。

后续正式启动命令见 `E5_2H_FEASIBILITY_V2.md`。现有启动器资格校验和手动启动入口保持原样；本轮测试记录写入新资格文件，不复用陈旧 Git 资格身份。

## 验证与保留问题

最终回归195项通过，真实退出码0，日志在本轮证据目录 `regression_final.*`。823186条真实评分逐字段对照通过；全部14605144条已保存事件的校准、完整node/proxy CSV、diagnostics及正式指标复核全部exact。所有有界长作业均退出0，任务结束不留持续监控。

原版与最终版GPU设备负载不相同（全程平均52.8%与4.7%），1.347倍是观测结果。受控整数查询1.410倍和真实native单项1.232倍支持优化本身有收益，但不能将全部端到端差异归因于代码。窗口154只改善4.2%，GC及CSV写回长尾仍未消除，详见诊断报告。
