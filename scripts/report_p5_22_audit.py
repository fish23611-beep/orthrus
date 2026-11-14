#!/usr/bin/env python3
"""生成P5-22恢复合同、未来执行计划和中文审计报告；无模型执行。"""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
from zoneinfo import ZoneInfo
from audit_p5_22_recovery import REPO,OLD,NEW,FORMAL,BASE,CODE,read,write,sha,git

GPU=Path('/mnt/datadisk/yby/mstc/artifacts/p5_21_gpu_acceptance_20261114_114605')

def main():
 p=argparse.ArgumentParser();p.add_argument('--audit-root',type=Path,required=True);a=p.parse_args();root=a.audit_root
 asset=read(root/'p522_experiment_asset_manifest.json');details=read(root/'p522_checkpoint_detail.json');probe=read(root/'p522_cpu_load_probe.json');cost=read(root/'p522_training_cost_assumptions.json');progress=read(root/'p522_progress.json');scenarios=list(csv.DictReader((root/'p522_training_cost_scenarios.csv').open()))
 for ds,dsasset in asset['数据集'].items():
  c=dsasset['旧合同'];assert c['initial_shared_parameters_match'] and c['resolved']['A']['detection']['gnn_training']==c['resolved']['B']['detection']['gnn_training']
  assert dsasset['最终状态']['git_commit']==BASE
 assert not git(OLD,'diff',BASE,'HEAD','--','src','scripts/run_p5_19_paired.py','scripts/launch_p5_19_paired_training.sh')
 assert not git(NEW,'diff',CODE,'HEAD','--','src','config')
 resume=dict(审计状态='PARTIAL',审计任务执行完成=True,解释='真实CUDA Epoch边界连续性及新B完整Epoch/VAL成本未证明；本轮按授权不执行，独立入口与条件情景已交付',E3_A=dict(分类='REUSE_SAFE',范围='六轮TRAIN/正常VAL及checkpoint选择资产可复用；最终检测评估尚未完成',最佳Epoch=6,最佳VAL=asset['数据集']['THEIA_E3']['manifest']['epochs'][-1]['val_type_ce'],checkpoint=asset['数据集']['THEIA_E3']['最佳A'],来源代码=BASE),E5_A=dict(分类='UNVERIFIED',可用边界='Epoch3已完成后，Epoch4从第一批/空历史开始',CPU加载='9个真实checkpoint拓扑/参数/Adam恢复零误差，CPU RNG恢复通过',CUDA连续性='本轮未执行，禁止标为RESUME_EXACT',推荐代码=BASE,原入口='--resume-run存在；同旧源码/相同6轮合同可走正式加载路径',直接P5_21续训='旧合同code_sha256.rcd_sampler不同，run()完整合同比较会拒绝；不是权重结构不兼容',中途Epoch4='RESTART_REQUIRED；无批级权重/Adam/RNG/cursor，19400批不能续接'),E3_B=dict(分类='RESTART_REQUIRED',实际中断='已完成Epoch1全部8045个TRAIN Batch并进入VAL，VAL结束前未发布checkpoint/manifest',旧TRAIN小时=cost['实测与锚点']['THEIA_E3']['E3B完整TRAIN秒']/3600,不能复用='日志进度、A checkpoint或P5-21性能快照/trace均不能补造中断B的模型/Adam/RNG'),E5_B=dict(分类='RESTART_REQUIRED',含义='原本未开始，需按P5-21独立Seed0初始化完整六轮',代码=CODE,A权重初始化B=False),跨版本科学可比性=dict(结论='相同固定实验矩阵内可以比较，须保留来源并统一正常校准及后续评估',共同模型与数据协议=True,A_B独立同Seed共享参数初始化=True,唯一生产差异='rcd_sampler.py严格等价实现',GPU等价证据=str(GPU/'gpu_acceptance_summary.json'),当前CLI混合来源组装='UNVERIFIED：底层freeze_profile可引用已核验checkpoint，但现有paired/evaluate入口没有两个异源manifest参数；须另行显式组装且记录来源，不可删除code_sha256冒充同版本'),字段审计={'Scheduler':'未使用，缺字段合理','GlobalStep':'无显式global step；Epoch边界按已完成manifest推导，不能把逐参数Adam step当全局计数','Loader':'确定性source.batches生成器，无shuffle/worker随机状态，order_hash及窗口边界固定','history':'每轮reset；VAL前reset+完整TRAIN数据回放；post-VAL checkpoint后下一轮再次reset，故无需携带上一轮HistoryStore/目录','RNG':'Python/NumPy/Torch CPU与单逻辑cuda:0状态存在；本轮仅CPU应用，CUDA状态保留未应用','源码数据':'checkpoint仅config_hash，commit与数据身份靠外部合同/日志/manifest关联','atomic':'checkpoint.pt使用直接torch.save，非原子；training_manifest/status JSON为临时文件+os.replace，未fsync。现有9个checkpoint SHA/读取均有效'},必要待解决项=['真实Epoch3→4 CUDA连续性零误差验证（GPU1独占空闲后，另获授权）','原源码A续训与新B产物异源合并/冻结的显式来源验证，禁止改旧合同或复制冒名','完整B首Epoch含VAL/replay成本门禁，仍保持epochs=6；现有入口没有stop-after-epoch选项','Seed1/2当前parser/config_for拒绝，路径seed_0硬编码；须后续独立支持和验收，不能直接传seed=1','完整库版本/数据字节级归档不在旧checkpoint中；本轮仅重核正常数据文件size/mtime及metadata SHA，未全量重哈希23GB缓存'])
 write(root/'p522_resume_contract.json',resume)
 planned=[]
 for ds,d in asset['数据集'].items():
  for model in ('A','B'):
   c=d['旧合同'];oldA=model=='A';planned.append(dict(数据集=ds,模型=model,Seed=0,状态='仅计划，未启动/未创建目录',动作='直接引用六轮旧资产' if ds=='THEIA_E3' and oldA else 'GPU连续性通过后从Epoch3继续4至6' if oldA else '独立初始化六轮新训',生产代码=BASE if oldA else CODE,建议未来专用工作树='/home/yby/mstc/code/orthrus-formal-A-ff1181' if oldA else '/home/yby/mstc/code/orthrus-formal-B-346118',本轮未创建生产工作树=True,现有冻结树HEAD=asset['源码']['P5-20' if oldA else 'P5-21']['HEAD'],数据身份文件SHA=d['数据身份文件SHA256'],正常manifest_SHA=d['正常数据manifest_SHA'],统计SHA=d['统计SHA'],事件顺序SHA=c['train_order_sha256'],配置ID=d['配置ID'] if oldA else __import__('mstc.experiment_utils',fromlist=['stable_config_hash']).stable_config_hash(c['resolved']['B']),引用旧权重=d['最佳A'] if oldA else None,禁止用A权重初始化B=not oldA,未来新产物目录=f'/mnt/datadisk/yby/mstc/artifacts/formal_seed0_<另行批准后时间戳>/{ds}/seed_0/{model}',固定物理GPU=0 if ds=='THEIA_E3' else 1,初始化='B重新build+seed_all(0)，不是加载A六轮；A续训build后load完整状态，不再seed覆盖恢复RNG',停止条件='哈希/配置/字段不符、非有限值、CUDA不等价立即停止；B首完整Epoch回执后进行成本审查，不缩短六轮科研预算'))
 plan=dict(方案='S1优先但有CUDA连续性门禁；失败或无法证明则S2；不推荐S3',当前阶段='P5-22审计完成即停止，不进入下一轮或启动训练',运行=planned,资源排期='初检GPU1为其他用户zzz PID1727289使用，末次查询已无计算进程；本轮未停止或抢占，未来仍须重查独占空闲且另获授权再安排。固定映射GPU0 E3-B；GPU1 E5-A4至6→E5-B1至6',灵活调度='A/B独立，E5-B科学上无需等待A；若允许且验证跨物理GPU连续性，可GPU1先长E5-B，GPU0 E3-B后补E5-A，减少关键链。当前最小探针只认证原GPU1，灵活下界非可执行承诺',单轮试运行='需先实现/验收外层checkpoint回调暂停：保持配置epochs=6，在SELECT_CHECKPOINT完整回执发布后退出；不能用epochs=1再篡改为6，否则合同/hash不符。该Epoch可作为正式第1轮继续复用',Seed1_2='待Seed0完整训练、正常冻结与另行授权评估完成后，每Seed独立初始化完整A/B六轮；先解决seed参数/目录硬编码，成本按S3情景预留，不复制Seed0权重/RNG',TEST='当前不运行；所有成本另加未知U_TEST，检测指标只有统一冻结后另行授权才可产生')
 write(root/'p522_proposed_execution_plan.json',plan)
 out=[];add=out.append
 add('# P5-22：MSTC-RCD 正式恢复可行性与训练成本审计')
 add(f'\n**状态：PARTIAL。审计工作已完成；真实CUDA续训连续性与完整B Epoch成本仍未证明。** 本轮没有训练更新、完整TRAIN replay、CUDA计算、真实TEST或正式重启。\n\n生成时间：{datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}。证据目录：`{root}`。')
 add('\n## 1. 资产、代码身份与本轮边界')
 add(f'\n独立分支`audit/p5-22-formal-recovery-cost`，工作树`{REPO}`，基于P5-21报告提交`dcbafb12b060920052fab65748789fa65c6142c1`。冻结生产源码为A旧版`{BASE}`、B新版`{CODE}`。原两棵树未修改；报告/审计提交及最终工作区状态见release_identity.json。本轮只提交审计代码/文档，不push。')
 add('\nGPU0空闲；GPU1初检由zzz的PID1727289使用，本轮没有CUDA分配或向任何实际进程发信号。旧正式Python/wrapper PID均已退出，真实退出143；旧status.json的RUNNING是遗留状态，未被本轮改写。用户已说明2026-11-14 11:40主动停止。初检MemAvailable约109.6GiB、Swap已占约7.35GiB，但两个实时vmstat区间si/so=0、wa=0；不清理Swap/缓存。')
 add('\n九个checkpoint均与完成Epoch回执SHA一致，可信CPU加载成功、模型及Adam均有限。先尝试weights_only=True；原torch.save使用pickle.HIGHEST_PROTOCOL（本环境协议5），安全加载器不支持相关指令，记录错误后仅对已逐一核验SHA的可信本地文件用weights_only=False回退。不是对不可信文件关闭安全限制。checkpoint不内嵌Git/data来源；以下来源由启动status、合同源码摘要、配置与manifest关联，不冒充checkpoint内嵌字段。')
 add('\n当前正常缓存567个窗口文件尺寸/mtime与旧身份记录一致，dataset_manifest和time_statistics实际重算SHA匹配。metadata/身份文件SHA、W2V与预处理来源均保存；未全量重哈希约23GB原始正常Tensor文件，因此身份SHA不是每个缓存字节的完整证明。未读取TEST事件或攻击标签。')
 add('\n## 2. 九个真实checkpoint与VAL选择')
 add('\n| 数据集/A | Epoch | MiB | VAL Type CE | Adam逐参数step | SHA256 |\n|---|---:|---:|---:|---|---|')
 for ds,checks in details.items():
  for x in checks.values():add(f'| {ds} | {x["Epoch"]} | {x["大小"]/2**20:.3f} | {x["VAL_Type_CE"]:.9f} | {x["AdamStep"]} | `{x["SHA256"]}` |')
 add('\n完整绝对路径、修改时间、来源代码、实际字段和安全加载原因见p522_checkpoint_inventory.csv及p522_checkpoint_detail.json。没有B checkpoint、批级快照或孤立权重可供恢复。原status在E3-B阶段仍携带最后的A/epoch_006引用，不能把它当B权重。')
 add('\nE3-A六轮VAL依次为 '+', '.join(f'{r["val_type_ce"]:.9f}' for r in asset['数据集']['THEIA_E3']['manifest']['epochs'])+'，最小为Epoch6（并列取最早规则未触发），选择已由真实manifest核验。可复用训练/VAL及选中权重，不必重训；但没有calibrator、正常阈值冻结、raw/calibrated预测或检测metrics，不能把0.642089880的VAL CE当完整检测结果。')
 add('\nE5-A前三轮VAL为 '+', '.join(f'{r["val_type_ce"]:.9f}' for r in asset['数据集']['THEIA_E5']['manifest']['epochs'])+'，前三轮当前最佳Epoch3；完整六轮最佳仍需4–6轮VAL后重选。不能将三轮实验当六轮完成。')
 add('\n## 3. 实际恢复合同：Epoch边界与中途恢复')
 add('\n| 对象 | 分类 | 证据与限制 |\n|---|---|---|\n| E3-A六轮 | REUSE_SAFE | SHA/结构/6轮VAL完整，仍需统一正常校准及后续评估 |\n| E5-A Epoch3→4 | UNVERIFIED | 模型/Adam/四类RNG齐全，真实CPU加载通过；真实CUDA连续性本轮未执行 |\n| E5-A Epoch4已做19400批 | RESTART_REQUIRED | 没有批级模型、Adam、RNG和cursor；只能在验证后从Epoch4第1批重做 |\n| E3-B | RESTART_REQUIRED | 全TRAIN已结束但VAL未完成、尚无checkpoint；必须独立初始化Epoch1 |\n| E5-B | RESTART_REQUIRED | 原本未开始；含义是新训完整六轮，无旧状态可续 |')
 add(f'\n代码依据：[train_model]({REPO}/src/mstc/paired_experiment.py:202)先build并校验初始共享参数，再建立Adam，resume只从连续的已完成Epoch manifest取最后checkpoint，check_ref后load_training_checkpoint(...restore_rng=True)，然后range(len(rows)+1,6+1)。每Epoch先reset_state/train，再从source.batches(train)首事件训练；encoder.reset同时清空last_scale_mask，A的time-gap任务关闭且last_seen字典清空；GraphReindexer在MSTC此路径仅持有引用，没有需要续接的随机采样游标；VAL前[replay]({REPO}/src/mstc/paired_experiment.py:133)再次reset并完整TRAIN数据回放，之后正常VAL、save、hash，最后原子发布manifest。下一Epoch再reset，因此Epoch4不应先重放完整TRAIN，也不需要保存Epoch3末的HistoryStore/目录。')
 add(f'\n[保存/加载函数]({REPO}/src/data_utils.py:2430)实际字段：format_version=2、model_state_dict、optimizer_state_dict、epoch、config_hash、Python random、NumPy MT状态、Torch CPU ByteTensor、单逻辑cuda:0的16字节CUDA状态。没有scheduler（实际也未用），没有显式global_step、batch_cursor、HistoryStore、候选目录或索引。DataLoader不存在：是固定排序窗口生成器，无shuffle/worker RNG，数据顺序hash明确。全局完成批数可由已完成Epoch与窗口ceil(N/512)推导，不能以任一参数的Adam step代替。E5 Epoch3实际step为72906/72909，E3 Epoch6为48264/48270；部分参数冷启动无梯度是代码路径相关计数，并非缺批证明。')
 add('\n九个真实权重在同参数拓扑的小CPU模型上通过原API加载，39个模型张量与39个Adam状态逐项零误差，CPU RNG恢复通过，另验证九份完整CPU随机状态及后续Python/NumPy/Torch序列精确、Adam平方矩非负（p522_rng_cpu_sequence_probe.json）；仅登记首批节点以避免全量历史内存，没有forward或optimizer.step。这不是实际Epoch4恢复试验，CUDA RNG未应用，不能据此标RESUME_EXACT。旧checkpoint没有完整软件环境/代码清单内嵌，正式恢复前还须冻结当前同一venv、PyTorch/CUDA/driver及确定性设置。')
 add('\ncheckpoint.pt是直接torch.save，非原子写；JSON回执使用tmp+os.replace但无fsync。当前九个文件没有损坏，非原子保存是未来中断风险，不是本轮发现的损坏。SIGTERM默认退出不会安全保存批状态，所以两个status遗留RUNNING，wrapper143才是真实终态。')
 add('\n## 4. 跨版本、公平比较与独立初始化')
 add(f'\n真实逐文件code_sha256验证：旧树与启动合同一致；旧版到P5-21的生产src差异仅rcd_sampler.py。A的model/factory/encoder、参数顺序、Adam、数据、6轮/512/[8,8,8]、VAL Type CE选择路径不变。P5-21 GPU证据385 passed、12组旧/新零误差进一步支持严格实现等价；它不代替实际Epoch3续训验证。科学协议上可以用旧A与新B比较，须明确旧A训练来源ff1181ad、新B来源346118b，统一正常校准、阈值、评分与未来评估；不能复制旧文件冒充P5-21训练。')
 add(f'\n工程入口仍有障碍：[run_p5_19_paired]({REPO}/scripts/run_p5_19_paired.py)确实支持--resume-run，但完整contract!=previous时拒绝。code_sha256中rcd_sampler变化会让新P5-21直接续旧A被拒绝，即使A数学完全不变。最低风险是用旧冻结源码完成E5-A续训，B在新源码--mode B独立训练；不删除合同字段绕过保护。独立A/B产物的统一freeze需要显式来源组装，现有paired/evaluate CLI没有双manifest导入参数；底层freeze_profile/verify_frozen有可复用的检查接口，后续需专门验证组装工具。本轮不改生产入口。这里只复用本次P5-20成对A，不能拿更早配置不匹配的旧no_time结果替换。')
 add('\nB每次build先seed_all(0)，从原协议的独立初始化出发，旧合同已保存A/B共享初始参数摘要匹配；不是接着A六轮权重训练。禁止加载A权重、optimizer或缩减B轮数来省成本。B须完成6轮TRAIN/VAL并按normal VAL Joint选主checkpoint，同时保留Type CE补充选择；C/D复用主B，无独立训练。之后还需normal校准、TopK5/include_dst、q=.999阈值、完整来源冻结；只有权重不等于正式评估完成。')
 add('\n## 5. 实测成本、时序纠正与已损失工作')
 add('\n| 对象 | TRAIN均值(h/Epoch) | TRAIN replay均值(s/Epoch) | VAL+保存/Hash等残差均值(s/Epoch) | 总均值(h/Epoch) |\n|---|---:|---:|---:|---:|')
 for ds,d in asset['数据集'].items():
  rr=d['manifest']['epochs'];add(f'| {ds}-A | {statistics.mean(x["train_seconds"] for x in rr)/3600:.4f} | {statistics.mean(x["replay"]["seconds"] for x in rr):.2f} | {statistics.mean(x["epoch_seconds"]-x["train_seconds"]-x["replay"]["seconds"] for x in rr):.2f} | {statistics.mean(x["epoch_seconds"] for x in rr)/3600:.4f} |')
 add('\nE3-B在2026-11-13 19:10:17（北京）进入TRAIN，2026-11-14 11:40:48进入VAL，完整8045批TRAIN约16.5086小时。日志每100批才打印，最后显示8000不是实际只做8000；VAL状态沿用旧events字段也不是总事件数，真实完整TRAIN是4063357事件。进入VAL意味着训练循环已经退出，模型和Adam仍只在进程内，未完成VAL就未保存首个B checkpoint，故这16.51小时仍无法恢复。')
 add('\nE5-A Epoch4最后确认日志为Batch19400、9889786事件，至少完成该轮约79.8%批；真正中断cursor并未保存，不能把末次日志当精确停点；无批级快照，不能续19401。已完成3轮总耗时约17.23小时可条件保留，当前不完整第4轮约4.05小时不能保留。E3-A六轮约4.79小时可以直接保留；S3重做它没有协议上的必要。')
 add('\nVAL与保存/Hash未分别插桩：只能实测合计残差。情景用0.2/1/5秒保存预留从A残差中拆分，不能把分拆值当实测，也不重复计入总成本。A TRAIN已含reset；B从进度时间积分不含进入TRAIN状态前的reset，另预留0.5/3/20秒。新索引正常训练/回放时增量维护已包含相应成本；GPU快照index_restore约秒级不是每Batch或每Epoch额外必需费用。')
 add('\n## 6. 三种方案、公式与不确定性')
 add('\n单卡总数是隔离执行的预算；两卡并发若均受统一IO预留影响，CSV另列总占卡预留，基准S1约292.5 GPUh。GPU小时定义为持卡进程墙钟（含CPU采样、回放、IO等待），不是SM活跃积分。所有数值只覆盖剩余TRAIN+正常VAL+选模冻结，**另加未知真实TEST成本U_TEST与资源排队Q**，不能当完整检测结果的完工承诺。初检GPU1他人使用、末次资源查询已空闲；未来启动的排队时间仍须重查，不给具体完成日期。')
 add('\nE3-B用完整旧Epoch相邻进度区间Δt_i积分ΣΔt_i/s(f_i)，s按真实GPU Early/Middle/Late锚点线性插值；基准中后期用6批扩展更低的中位/汇总比，乐观用原3批锚点，保守不假设加速。E5-B没有正式曲线，用三轮真实E5-A区间乘同历史GPU3批B/A耗时倍率m(f)，再取中位并乘0.75/1/1.75；这只是带假设的成本代理，不是实测B完整Epoch。B VAL用A残差×同片段forward B/A倍率×0.6/1/2代理，replay预留A的2/5/20倍；正常freeze最多一次A+两次B选择，含额外校准预留。详见JSON，保守情景也不是严格上界。')
 add('\n| 方案 | 情景 | 单GPU总占卡h | 固定双卡理论h | 加并发IO预留h | 灵活双卡理想下界h |\n|---|---|---:|---:|---:|---:|')
 for r in scenarios:add(f'| {r["方案"]} | {r["情景"]} | {float(r["单GPU占卡总小时"]):.1f} | {float(r["双GPU固定映射理论小时"]):.1f} | {float(r["双GPU含IO预留小时"]):.1f} | {float(r["双GPU灵活分配理想下界小时"]):.1f} |')
 add('\nS1：复用E3-A，E3-B重训，E5-A从3续4–6（通过GPU连续性后），E5-B新训；S2仅将E5-A改为从头6轮；S3再将E3-A也从头6轮。S1对S2约省17.2占卡小时，S1对S3约省22.0小时；中断B与A4批状态缺失带来的损失不能通过拷贝或日志补回。')
 add('\n| 数据集/B | 情景 | 六轮TRAIN h | 六轮正常VAL h | 六轮回放 h | 最多两份B冻结 h | B六轮加正常冻结总h |\n|---|---|---:|---:|---:|---:|---:|')
 for x in cost['分项B成本']:add(f'| {x["数据集"]} | {x["情景"]} | {x["B六轮TRAIN小时"]:.1f} | {x["B六轮VAL小时"]:.1f} | {x["B六轮Replay小时"]:.2f} | {x["B两份选择冻结小时"]:.1f} | {x["B六轮加正常冻结占卡小时"]:.1f} |')
 add('\n这些较宽情景是计划预算，不是统计置信区间；E5候选/VAL目录增长可能使模型低估成本。E3旧B部分区间与P5-21 CPU验证重叠，存在资源干扰风险，不能把旧曲线当严格无扰动benchmark。必须通过首个完整B Epoch（包含VAL/replay/保存）校准后再承诺剩余排期。')
 add('\n## 7. 最小成本计划与资源分配（未启动）')
 add('\n推荐有门禁的S1；GPU恢复不能证明则S2，不推荐S3。先另获授权运行下述两批GPU1连续性探针，再决定E5-A续训。GPU0执行E3-B，GPU1在空闲后完成E5-A4–6再E5-B，保持原物理映射更容易保证可复现。A/B独立，科学上B无需等待A；若未来跨卡验证通过，可先GPU1长E5-B，GPU0在E3-B后做E5-A，缩短关键链。当前灵活双卡下界忽略依赖/跨卡验证，不可直接作为严格恢复方案；不能简单把总GPUh除2。')
 add('\n未来生产路径与输出仅写入p522_proposed_execution_plan.json，未创建：A专用冻结ff1181工作树、B专用冻结346118工作树；现有树HEAD99a544/dcbafb1有文档提交，必须区分“实际HEAD”和“生产源码SHA”。每项计划给出旧资产引用、代码SHA、正常data身份SHA/manifestSHA/statisticsSHA、事件顺序hash、A/B配置ID、新目录模板与停止条件。绝不复制旧A冒充新代码训练，B checkpoint/hash在真实产生前保持未知。')
 add('\n首Epoch成本试运行不能传--epochs 1后再假称6轮：它会改变config_hash/合同。应维持epochs=6，通过未来外层status回调在SELECT_CHECKPOINT完整回执发布后安全暂停并验收，之后从同一第1轮checkpoint继续2–6。现有正式CLI没有stop-after-epoch开关；该控制须另行准备验收，不能现在自动启动六轮赌中途停止。')
 add('\n当前seed parser仅允许0，config_for也拒绝非0，目录seed_0硬编码。Seed1/2须后续先实现独立seed路径/合同并验收，每Seed重新完整A/B六轮，不能复用Seed0权重/RNG；按S3情景另行预留，未执行。Seed0的检测指标仍需后续授权TEST，当前只能保留训练/normal VAL资产。')
 add('\n资源：九个旧A文件合计约84MiB，新增B权重大小可用GPU取证checkpoint的结构尺寸估算，数百MiB级存档不是主要磁盘成本；正常缓存已存在约23GB，不重复预处理。校准、逐事件CSV和未来TEST输出才是大项，TEST事件数未知时仅给5×N_TEST×每行估计字节的容量公式，不凭空给总量。GPU峰值证据来自P5-21所测窗口，不能保证全Epoch；CPU额外索引最高约数百MiB，E5正常VAL约397万条Python记录的校准峰值未测。两卡并行要错峰回放/校准、持续看RSS/Swap/IO，不能仅以空闲显存判断无风险。初检GPU1他人使用、末次已空闲，未来排队仍不在理论历时内。')
 add('\n## 8. 最小连续性验证入口（本轮仅生成/编译）')
 add(f'\n`scripts/validate_p5_22_resume_cuda.py`严格核对旧源码字节合同与真实E5 epoch3 SHA；相同真实C0模型/Adam/RNG状态构造直接连续参考与原API保存加载恢复，在GPU1运行Epoch4最初两批（512、不做完整replay），比较实际事件/邻居/有序记录/GNN输入输出/loss/全梯度/参数/Adam/CPU+CUDA RNG/HistoryStore，零容差。另在首批真实更新后保存带ONLY_VALIDATION_NOT_FORMAL侧录的C1，原模型不间断继续第2批；新模型加载C1并仅重建第一批数据历史后继续第2批，作真正保存前后连续性比对，避免只有“同一文件加载两次”的循环证明。C1不是正式Epoch4完成资产，不得用于正式resume/选模。三条原始Tensor轨迹先保存；差异即FAIL并保存失败，不跳样本或放宽容差。只有通过该验证才可考虑将UNVERIFIED更新为RESUME_EXACT。此探针从真实C0状态开始，不回溯证明已经丢失的旧Epoch4，也不自动正式续训。')
 add(f'\n未来独占GPU1且另获执行授权后：\n\n```bash\ncd {REPO}\nGPU_EXECUTION_AUTHORIZATION=1 CUDA_VISIBLE_DEVICES=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\\n PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\\n /home/yby/mstc/envs/mstc-pids/bin/python scripts/validate_p5_22_resume_cuda.py \\\n --repo {OLD} --physical-gpu-id 1 --batches 2 --output /全新连续性证据目录\n```')
 add('\n此命令本轮未执行。忙卡拒绝、复用原GPU授权及锁；不支持把恢复随意迁移至物理GPU0。正式安全启动应新目录、源/数据/配置/参数/RNG校验、固定单可见设备、nohup+setsid、GPU锁、busy检查、真实退出码原子回执；监控同时核对PID身份、进度年龄、exit_code、checkpoint哈希，不能只看RUNNING。')
 add('\n## 9. 减少中断损失的建议（未改生产源码）')
 add('\n保留原子发布的已完成Epoch回执；checkpoint改为新临时文件写入/flush/fsync后原子rename，再发布manifest。尤其在TRAIN结束、VAL开始前保存带明确phase的可恢复权重/Adam/RNG，可避免E3这次16.51小时全部丢失。每100–500批在完整optimizer step及历史事务提交后保存批级状态与next cursor、源/data/config/参数顺序、RNG、HistoryStore/候选目录或可验证前缀重建信息，以及累计loss分子、已处理events/batches和有效耗时；不从日志补造状态。SIGTERM/用户暂停应只置安全保存请求标志，在Batch边界确认发布后退出，不能在异步CUDA/半个Adam更新中直接序列化。以上均需新版本连续性验收，未在本轮实现。')
 add('\n## 10. Q1–Q8结论')
 add('\n1. **E3-A：可复用六轮训练/VAL及Epoch6最佳权重，不重训；不是检测评估已完成。** 依据9文件清单中6份E3 checkpoint及manifest六轮Type CE。\n2. **E5-A：当前UNVERIFIED；字段与CPU加载支持可行性，但未证明真实CUDA续训。** 原入口有resume-run，必须保留旧源码/同预算并通过两批验证，不能仅load state_dict。\n3. **E3-B：必须从Epoch1重新初始化。** 真实日志已进VAL，但B checkpoint/manifest不存在，进程状态已丢失；A状态不能替代。\n4. **E5-B：六轮TRAIN约105–245 GPUh，连正常VAL/回放/最多两份冻结约121–303 GPUh，基准约167 GPUh；均为条件情景而非全Epoch实测，另加未知TEST。** 公式及预留见cost JSON/CSV。\n5. **旧A与新B科学上可公平比较，须保留双来源并统一后处理；当前CLI不能无检查混装。** 共同路径源码一致、旧合同共享初始化匹配、P5-21 GPU严格等价支撑。\n6. **S1剩余正常阶段预算约214–430 GPUh，基准约266 GPUh，另加U_TEST与排队；不是“完整含TEST结果”已知成本。** 通过续训门禁相较S2约省17.2h，相较S3约省22.0h。\n7. **默认GPU0 E3-B，GPU1 E5-A→E5-B；双卡关键链取max而非总量/2。** 灵活调度可能缩短，但迁卡连续性未证明，未来启动还须重新核验资源和排队。\n8. **重启前必须解决CUDA恢复证明、异源manifest冻结、首Epoch成本校准/安全停点、原子/中断保存及未来seed路径。** 本轮审计完成即停，不进入P5-23，不启动训练或TEST。')
 output=REPO/'docs/P5-22_MSTC_RCD_FORMAL_RECOVERY_COST_AUDIT_ZH.md';output.write_text('\n'.join(out)+'\n');(root/output.name).write_text(output.read_text())
 write(root/'p522_audit_summary.json',dict(状态='PARTIAL',授权内审计已完成=True,checkpoint核验数=9,CPU真实加载检查数=len(probe['检查']),CUDA更新=0,完整TRAIN回放=0,正式重启=False,TEST=False,新Seed=False,产物=str(root),报告=str(output),需另行验证=resume['必要待解决项']))
 print('中文审计报告、恢复合同与仅计划执行表已生成，状态PARTIAL；没有启动任何训练。')
if __name__=='__main__':
 import sys
 sys.path.insert(0,str(REPO/'src'))
 main()
