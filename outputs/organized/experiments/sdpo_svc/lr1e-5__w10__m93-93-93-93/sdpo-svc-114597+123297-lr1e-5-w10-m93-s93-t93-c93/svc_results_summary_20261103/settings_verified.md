# SVC 对照实验设置核实记录

核对时间：2026-11-03。核对范围：此前大表中全部10条实验链的 warmup、数据选择、训练预算、长度上限、种子与历史可比性。未提交或重跑训练。

证据优先级：运行时打印的配置与实际步数、本地 W&B 保存的 config.yaml、实验 provenance、对应历史 Git 版本的实现。当前脚本默认值不作为历史设置证据。

| 设置组 | 作业 | 方法 | Math/Science warmup | 训练选样 | data.seed（Math/Science） | 训练回答上限 | 每任务预算 |
|---|---|---|---|---|---|---:|---|
| A | 196419 | SDPO | 0/10 | 各3000；Math文件前3000，Science四学科随机抽样 | 42/42 | 2048 | 1 epoch / 93 updates |
| A | 198314 | SDPO-SVC | 0/10 | 同A组，数据选择哈希一致 | 42/42 | 2048 | 1 epoch / 93 updates |
| B | 196420 | SDPO | 10/10 | 与A组数据选择相同 | 42/42 | 2048 | 1 epoch / 93 updates |
| C1 | 124450 | SDPO | 10/10 | 每任务取前3000行再过滤；Math/Science/Tool/Code均shuffle=False | None/None | 8192 | 1 epoch / 93 updates |
| C2 | 114597→123297 | SDPO-SVC | 10/10 | Math前3000；Science/Tool/Code随机3000；data.seed=None | None/None | 8192 | 1 epoch / 93 updates |
| C1 | 122088 | GRPO | 10/10 | 每任务取前3000行再过滤；Math/Science/Tool/Code均shuffle=False | None/None | 8192 | 1 epoch / 93 updates |
| D | 126004 | SDPO | 10/10 | Science四学科随机抽3000，seed42 | None/42 | 8192 | 1 epoch / 93 updates |
| D | 126005→152356 | SDPO-SVC | 10/10 | Science四学科随机抽3000，seed42 | None/42 | 8192 | 1 epoch / 93 updates |
| E | 152355 | SDPO | 10/0 | Science四学科随机抽3000，seed42 | None/42 | 8192 | 1 epoch / 93 updates |
| F | 152354 | SDPO | 0/10 | Science四学科随机抽3000，seed42 | 42/42 | 8192 | 1 epoch / 93 updates |

表中的2048/8192指训练回答上限。A/B组评测脚本使用8192回答上限、全量mean@8；本轮最后补查其他历史full-test启动记录时SSH连接超时，未对其回答长度新增未经证实的结论。

共有训练设置：基座 Qwen3-4B-Instruct-2507；学习率1e-5；warmup 后 constant schedule；训练 batch=32，PPO minibatch=32，microbatch/GPU=1；训练 rollout n=4，TP=2；prompt 上限2048；超过上限的训练 prompt 会过滤；各阶段选样上限3000。种子42的 actor 初始化和 dataloader seed 不等于随机选样的 data.seed。

## 已核实的关键差异

1. 历史 SDPO 124450 与 GRPO 122088：四阶段均 shuffle=False，在各任务文件拼接顺序上取前3000行后再过滤。各阶段 actor warmup=10。保存配置记录的 Git commit 均为675c17d7e356e4537b458ecbc937b39c826736f5。
2. 历史 SVC 114597：Math shuffle=False；Science/Tool/Code shuffle=True，且 data.seed=None。前三阶段 Git commit 为afad0486eb0700858e0365fa8b8943e19e6d0f05。最终使用的 Code 续训123297的配置为shuffle=True、data.seed=None，commit为675c17d。
3. 因此C1与C2不是仅SVC开关不同的同设置对照。除了随机选样，114597与124450的验证频率、验证采样数量、训练验证比例和agent worker数量也不同。
4. D组126004与126005（152356为恢复校正/补测）：Science都是warmup=10、data.shuffle=True、data.seed=42，抽样索引哈希一致；Math模型分别来自124450与114597，其Math warmup均为10，但模型本身及此前训练历史不同。
5. E组152355：Math warmup=10、Science warmup=0。F组152354：Math warmup实际0、Science warmup=10。F的Math配置lr_warmup_steps=-1且ratio=0，历史fsdp_workers.py将其转换为0步。
6. A/B组最大回答长度2048；历史C/D/E/F为8192。因此A/B与历史组不能作为仅SVC开关变化的对照。A组196419和198314的数据选择哈希及共有源码哈希一致，训练命令除名称/路径外一致；两次独立训练Math，尚非共享同一Math checkpoint的干预实验。
7. A/B组data.seed=42、rollout seed=0；历史C组data.seed=None、rollout seed=None；D/E/F的Science data.seed=42，但rollout seed仍为None。

## 不能从配置重建的内容

历史SVC的Science/Tool/Code用np.random.default_rng()在data.seed=None下抽样，随机源不受actor seed=42控制。在现有已核对记录中未找到当时保存的抽样索引，不能据配置还原当时的确切样本集合。这是历史记录缺失，不再标为待核实设置。


## Science 数据组成的进一步核对

依据本地留存的2026-10-19数据审计，四个训练文件行数依次为biology=450、chemistry=1890、material=841、physics=720。按已核实的文件拼接顺序和前3000行规则，构成为biology=450、chemistry=1890、material=660、physics=0；seed=42随机3000行的provenance记录则为biology=350、chemistry=1465、material=640、physics=545。

前3000行的数值是依据留存审计重建的；历史输入文件没有另外保存内容哈希，不能将该重建表述为已逐样本核对了当时的数据版本。确定无误的是：前3000行和随机3000行属于不同的选样规则，历史四阶段组不能作为SVC单变量对照。

## 对阳性结果的影响

A组仍支持单seed下的数学保留收益：Math最终+16.46pp，Math500最终+31.23pp；Math下降少16.04pp、Math500下降少29.95pp；GPQA+0.69pp，SciKnowEval-2.13pp。历史四阶段对比不能用来归因SVC。缺少同Math checkpoint、多seed以及Math/Science warmup=10/10的SVC配对对照，属于尚无对应实验，而非设置待核实。

## 原始证据

- settings_saved_configs.json：20份历史W&B配置的训练字段与Git版本。
- settings_training_records.json：配置字段的精简结构化记录。
- settings_log_extract.json / settings_key_evidence.json：日志路径、行号、训练设置摘录。
- evidence.json：A/B/D/E/F实验来源和原有指标。
- pair_196419_198314_audit.json：A组数据与源码匹配核对。
- settings_science_composition_from_audit.json：依据2026-10-19留存数据审计重建的Science前3000行学科构成。
- 额外远端数据内容补查进程被系统终止；随后仅读元数据的SSH补查超时。实际步数使用已有Step 93指标及已取得的日志核对，未据失败的补查产生新结论。额外核对历史full-test invocation的SSH请求也连接超时。
