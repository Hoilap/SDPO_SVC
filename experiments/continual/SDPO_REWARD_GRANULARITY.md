# SDPO：仅改变分布信号的回传粒度

状态：代码已实现，尚未启动训练。

## 两个实验组

| CLI --arm | 分布信号 | 回传方式 |
| --- | --- | --- |
| dense_js | 原版 top-100 + tail bucket、alpha=0.5 的 JS 散度 | 原版直接蒸馏 |
| sequence_js | 完全相同的 JS 散度 | 有效 token 上取 mean，stop-gradient 后作为回答共享的标量信号 |

不切换 sampled log-ratio，不切换 reverse KL。两组复用同一 sdpo 配置和现有 warmup pilot 入口。
组间训练配置只改变 self_distillation.gradient_mode；实验名称、输出目录不同。
sequence_reward_reduction=mean 在两组都固定，原版 direct 分支不使用它。

## reward 与 advantage

以下流程保持原样：环境 scorer、反馈文本、成功阈值、teacher reprompt、示例选择、
蒸馏 mask、token_level_scores、token_level_rewards、KL-in-reward、compute_advantage、
GRPO 配置与归一化、teacher EMA、IS clip、rollout correction、loss aggregation、
entropy/reference KL 配置、优化器和学习率调度。

原 SDPO actor 不使用 trainer 算出的 GRPO advantage；实验组也不接入该 advantage。
不新增 group centering、whitening、reward clipping 或环境 reward 混合。
这里的“分布 reward”指蒸馏信号，不替换 trainer 的环境 reward。

## 唯一的学习规则改动

令原始 SDPO 的每位置散度为 D_it，有效 response/蒸馏 mask 为 m_it：

```text
原版： per_token_loss_it = D_it
序列： R_i = stop_gradient(-Σ_t m_it D_it / max(Σ_t m_it, 1))
       per_token_loss_it = -R_i * log πθ(y_it | x_i, y_i,<t)
```

随后两组都执行原有逐 token IS 加权和 agg_loss，没有新增 advantage 计算。
reward 聚合在 IS 加权前；mask 外 token 不参与聚合。
teacher 前向保留 no_grad，序列分支 detach 整个 R（包括其 student 分布依赖），
只有最后乘上的生成 token log-prob 参与反传。全 mask 样本梯度为零。

边界：原版直接分布蒸馏没有可原样搬用的序列 PG reward。
保留散度计算并聚合、detach 后乘 log-prob，必然改变梯度估计器；
不能声称这是原 JS 目标的等价或无偏改写。
D_it 不依赖当前位置采到的 action，序列信号可能通过后续位置的散度影响早期 action；
最后一个 action 的这类 score-function 项在严格 on-policy 条件下期望为零。
这是保留原 JS 信号并要求 stop-gradient 的实验含义，必须同时观察任务学习效果。
若只平均 D 然后直接 backward，仍然是直接蒸馏，不满足序列 reward 回传的定义。

## 长度与超参

- 训练及本入口的评测：回答最多 2048 token（不含 prompt）。训练固定
  data.max_response_length=2048 和 actor_rollout_ref.rollout.response_length=2048。
  vLLM 生成端执行 response_length 硬上限，避免短 prompt 多生成后再截断。
  teacher 上下文预算沿用原配置。
- 每任务最多 3000 条，train batch=32，rollout n=4，更新预算 93；Math 不打乱，Science 按 seed 打乱。
- lr=1e-5，warmup=10；mini-batch=32，micro-batch/GPU=1；4 GPU，rollout TP=2。
- teacher 为任务起始模型，init alpha=1，EMA rate=0.05。
- full-logit distillation=True，top-k=100，tail bucket=True，alpha=0.5。
- seed=42；仅保存最终 checkpoint 93；两组预算相同。
- 其余配置继承现有入口，运行前保存完整 config.yaml。
  不额外设置 entropy、KL、optimizer、scheduler、advantage 参数。

## 使用

在仓库根目录和已有 sdpo 环境中预览：

```bash
python -m experiments.continual.sdpo_reward_granularity \
  --arm sequence_js \
  --initial-model ../model/Qwen3-4B-Instruct-2507 \
  --train-files datasets/cl/math/DAPO-Math-17k/data/dapo-math-17k.parquet \
  --val-files outputs/sdpo_cl_try/124450/eval_data/math500.parquet \
  --output-root outputs/reward_granularity/sequence_js/seed42 \
  --seed 42 --evaluate --dry-run
```

基线改为 --arm dense_js，并使用独立 output-root。
确认后在已分配的 4 GPU 节点去掉 --dry-run。入口预检配置/数据，训练、合并 checkpoint、
执行离线谱分析；--evaluate 对最终保存点运行相同评测，回答上限也是 2048。
共享评测脚本默认长度不变，只有本实验显式传入 2048。
入口不会连接 manager 或提交作业，也不覆盖已有 output-root。

Science 延续：--stage science，初始模型用对应 Math 的 hf_models/step_93，
传入 Science train parquet，val-files 保留数学评测集。
为隔离 Math 起点更新谱的影响，建议所有组 Science 阶段统一用 --arm dense_js。
数学遗忘为 Math 后分数减去 Science 后数学分数。

## 谱分析与验证

measure_delta_spectrum.py 对 attention/MLP 七类投影矩阵计算
ΔW = W_checkpoint - W_task_start 的 FP32 exact SVD。
Bottom-50% 是最小 max(1, floor(min(m,n)*0.5)) 个奇异值。
输出 ΔW 范数、tail 范数、tail energy fraction、stable rank 和每矩阵奇异值。
整体范数按矩阵能量相加后开方；这是累计更新谱，不是瞬时梯度谱。
Science 默认相对 Science 起点。

数值测试覆盖 stop-gradient、原散度重用、mask、IS、空 batch 和谱指标。
入口测试检查两组 overrides 除模式与输出标识外一致，并检查训练/评测长度 2048。
完整 trainer/GPU 验证仍需训练环境。

## SDPO 组内奖励门控与非负归一化

这两个开关独立于 `gradient_mode`，默认关闭。建议第一轮消融保持
`gradient_mode=direct`，先验证门控，再添加权重，使用不同输出目录。

仅开启门控，在现有 SDPO 训练命令中追加：

```bash
actor_rollout_ref.actor.self_distillation.group_reward_gate=True \
actor_rollout_ref.actor.self_distillation.group_reward_weighting=none \
actor_rollout_ref.actor.self_distillation.group_reward_epsilon=1e-6
```

门控加组内非负归一化：将上面的 `group_reward_weighting` 改为
`abs_advantage`。每题至少生成两条 rollout，推荐保持原来的 n=4 或 n=8。
这些参数可追加到原始 Hydra trainer 命令。此文前面的 argparse 包装入口也支持
`--group-reward-gate`、`--group-reward-weighting abs_advantage`、
`--group-reward-epsilon 1e-6`；预览时保留 `--dry-run`，不启动训练。

具体算法：

1. 在完整 rollout 批次上按 `uid` 分组；之后再分片、切 minibatch。
2. 对组 g 的原始环境序列分数 r_i=sum_t score_it 计算
   mu_g=mean(r_i)、sigma_g=sqrt(mean((r_i-mu_g)^2))，不加入 KL 惩罚。
3. sigma_g>epsilon 时 z_i=(r_i-mu_g)/(sigma_g+epsilon)，否则令 z_i=0。
   门控 h_g=1[sigma_g>epsilon]；单样本组及恒等奖励组关闭。
   对二元奖励，就是仅保留同时有成功和失败回答的组；连续奖励按方差判断。
4. 保留原始教师反馈 mask b_i。仅门控时 w_i=h_g。
   非负归一化时，在 b_i=1 且回答有有效 token 的成员中计算
   a_bar_g=mean(|z_i|)，令 w_i=h_g*|z_i|/a_bar_g；门控开启且 a_bar_g=0 时权重为零。
   因而组内可用成员的平均权重为 1；不符合原始教师 mask 的成员仍不蒸馏。
   若只使用归一化、不启用门控，h_g 恒为 1；a_bar_g=0 时回退到原始均匀权重 1，
   不因恒等奖励、低方差或单样本组而隐式关闭蒸馏。原始教师 mask 仍然生效。
5. 计算原来的 token 级 JS/KL D_it，并使用原 loss aggregation 汇总
   w_i*D_it。权重 detach，仅乘分子；分母使用门控前的原始有效 token/样本数。
   原有 IS/rollout 权重、教师、反馈构造不变。
6. 若纯蒸馏 minibatch 在所有 actor rank 上都无有效目标，则跳过该次
   optimizer step 和相应 teacher EMA。局部 rank 为空但其他 rank 非空时继续
   同步反传。若另有 entropy/reference-KL loss，该项仍允许更新参数。

不要把带正负号的 z_i 直接乘到 JS/KL 上：负权重会鼓励学生远离教师。
`abs_advantage` 是额外的、可消融的非负重要性权重，不是 GRPO 的有符号优势，
也不是对 SDPO 目标的等价改写。组均值 z_i 相减后再以相同权重求和会抵消，
不应通过“先把每条损失减组均值，再全部相加”实现梯度中心化。

重要边界：关闭某个组只移除它的蒸馏梯度，不会冻结该组涉及的参数；其他组
仍可改变同一组共享参数。门控改变有效训练量，实验需报告门控比例，并比较
匹配新任务学习效果的检查点。随机 token mask 仍在 actor 内按原流程采样。
权重在完整组上预先计算，random mask 不会在单条 microbatch 内重新归一化。

诊断日志：`group_informative_fraction`、`group_weight_nonzero_fraction`、
`group_reward_std_mean`、`group_weight_mean`、`group_advantage_rms`，均带
`self_distillation/` 前缀；全局空 minibatch 记录 `skipped_group_minibatch`。
