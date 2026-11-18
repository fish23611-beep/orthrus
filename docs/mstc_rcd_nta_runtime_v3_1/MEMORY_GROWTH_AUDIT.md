# 长历史内存与存储

比较各版本、数据集和线程设置的 RssAnon、RssFile、进程峰值及窗口位置。RssFile 主要反映当前或近期被触达的源码、模型依赖和 mmap 页。V3 的只读窗口 LRU 持有至多 16 个窗，行缓存上限 32 MiB；已到达节点和角色的目录随可见数据增长。HistoryStore 的每节点容量固定。Native 每线程 shard heap 只保留当前距离层剩余 Top-K，临时容量与线程数、K 成正比。OpenMP 的线程栈和 libgomp 团队另计。有限数据观察适用于本轮真实 E3/E5 因果边界。

产物使用独立数据盘 Run ID。根盘保留本轮 ext4 工作树、现有 Git 元数据、锁、源码下加载所需的 Native 文件。承载多进程测试的短 IPC 目录及运行记录位于数据盘。大输出、实验日志和 CUDA trace 留在数据盘。现存的 V2/V3 证据、快照和原始数据只读。单次实验使用启动器的文件上限与超时。[进程峰值](MEMORY_SAMPLES.csv)

| 跑次 | RSS 峰值 GiB | 匿名峰值 GiB | 文件页峰值 GiB | 最大任务线程 |
|---|---:|---:|---:|---:|
| pair-5-v2-1 | 3.214 | 2.790 | 0.551 | 4 |
| pair-5-v3-1 | 3.237 | 2.784 | 1.219 | 4 |
| throughput-THEIA_E3-t8-1 | 3.476 | 2.257 | 1.285 | 8 |
| throughput-THEIA_E3-t2-1 | 3.482 | 2.255 | 1.285 | 6 |
| throughput-THEIA_E3-t4-1 | 3.475 | 2.255 | 1.290 | 8 |
| throughput-THEIA_E3-t1-1 | 3.483 | 2.261 | 1.286 | 5 |
| throughput-THEIA_E5-t8-1 | 3.957 | 2.703 | 1.236 | 12 |
| throughput-THEIA_E5-t2-1 | 3.963 | 2.708 | 1.238 | 6 |
| throughput-THEIA_E5-t4-1 | 3.978 | 2.723 | 1.238 | 8 |
| throughput-THEIA_E5-t1-1 | 3.967 | 2.714 | 1.236 | 5 |
| release-train-THEIA_E3-selected-1 | 3.472 | 2.253 | 1.284 | 6 |
| release-train-THEIA_E3-frozen-v3-1 | 3.483 | 2.253 | 1.288 | 5 |
| release-train-THEIA_E3-serial-1 | 3.499 | 2.267 | 1.291 | 7 |
| release-val-THEIA_E3-t2-1 | 3.253 | 2.809 | 1.216 | 5 |
| release-train-THEIA_E5-selected-1 | 3.963 | 2.708 | 1.237 | 12 |
| release-train-THEIA_E5-frozen-v3-1 | 3.955 | 2.701 | 1.237 | 5 |
| release-train-THEIA_E5-serial-1 | 3.955 | 2.701 | 1.236 | 5 |
| release-val-THEIA_E5-t8-1 | 6.150 | 4.584 | 2.241 | 9 |
| replay-THEIA_E3-1 | 3.088 | 2.497 | 1.147 | 9 |
| replay-THEIA_E5-1 | 5.145 | 4.202 | 2.177 | 6 |

相同 E3 五组正常配对的进程 RSS 峰值中位数，V2 3287 MiB，V3 3314 MiB。启动器根据各数据集选择默认线程。逐批峰值对应最远 3501（E3）和 1601（E5）的具体历史边界，完整正常回放的内存另列。本轮观察范围内没有出现持续增长且无法由已见节点、映射页或线程团队解释的异常。

设备可用空间采样以字节计。根盘 144,269,688,832 → 144,197,201,920。数据盘 2,411,018,530,816 → 2,410,158,739,456。数据盘 Run ID 归属 856,186,931 字节。ext4 工作树归属 33,301,286 字节，含检出的源码及 Native。全盘净值也受其他运行影响。STORAGE_GATE=PASS。
