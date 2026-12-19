# SVC 实验结果汇总（2026-11-03 核对）

**设置核实更新（2026-11-03）：** 最新设置与可比性结论见 [settings_verified.md](settings_verified.md)。历史四阶段SVC与SDPO/GRPO的选样规则和代码版本存在已确认差异；更新后的大表为 grouped_comparison.csv。

已只读核对 manager:/share/home/dengkn/SDPO_SVC 的指标、实验来源和 Slurm 状态。所有分数以百分数表示，下降幅度以百分点（pp）表示。

## 口径

- SVC 是任务边界的 Singular Value Calibration，基座为 Qwen3-4B-Instruct-2507；主实验日志确认 rank=64、alpha=1、strength=0.5。warmup 对照另记录 oversample=8、niter=2、SVC seed=0。
- 主表采用 SVC 后模型的全量 test，mean@8 是每题 8 次生成的平均评分，并非 best@8 或多数投票。Code 的 acc 可为测试用例通过比例，不能将其直接解释为整题完全解出率。
- Math 为 AIME24+AIME25（60题），Math500 500题，GPQA 198题，SciKnowEval 434题，Tooluse 68题，LiveCodeBench 400题。
- 旧 evaluation 目录下的训练验证发生在任务边界 SVC 之前；它们和 full_test 的模型、采样次数及题目范围可能不同，须分别阅读。
- 以下遗忘均为首次任务边界分数减去后续分数，反映当前评分规则下的下降；严格答案格式会影响数学分数，不能仅据此断定知识损失。

## 四阶段主实验：114597 → 123297

114597 完成 Math、Science、Tool 后，在 Code 阶段取消；123297 明确从 114597/03-tool-svc 接续 Code 并完成。前三阶段由 123854 补测，Code 由 123671 补测，四阶段均为 SVC 后模型的全量 test。

| 实验/阶段 | math | math500 | gpqa | sciknoweval | tooluse | livecodebench |
|---|---:|---:|---:|---:|---:|---:|
| Math 后 | 35.42 | 69.83 | — | — | — | — |
| Science 后 | 16.04 | 63.65 | 44.00 | 65.75 | — | — |
| Tool 后 | 13.96 | 60.00 | 38.32 | 65.06 | 55.15 | — |
| Code 后 | 9.58 | 57.15 | 33.27 | 65.01 | 54.60 | 60.08 |

| 数据集 | 首次分数 | 最终分数 | 下降 pp |
|---|---:|---:|---:|
| math | 35.42 | 9.58 | 25.83 |
| math500 | 69.83 | 57.15 | 12.68 |
| gpqa | 44.00 | 33.27 | 10.73 |
| sciknoweval | 65.75 | 65.01 | 0.75 |
| tooluse | 55.15 | 54.60 | 0.55 |
| livecodebench | 60.08 | 60.08 | 0.00 |

Code 是最后训练的任务，没有后续阶段，无法评估其遗忘。数学下降主要发生在切入 Science 时；SciKnowEval 与 Tooluse 在各自首次边界之后相对稳定。

## 历史 SDPO / GRPO 对照

| 实验/阶段 | math | math500 | gpqa | sciknoweval | tooluse | livecodebench |
|---|---:|---:|---:|---:|---:|---:|
| GRPO 122088 最终 | 1.46 | 41.73 | 26.01 | 34.85 | 0.00 | 6.59 |
| SDPO 124450 最终 | 3.33 | 47.08 | 34.09 | 62.73 | 41.91 | 58.98 |
| SDPO-SVC 114597→123297 最终 | 9.58 | 57.15 | 33.27 | 65.01 | 54.60 | 60.08 |

这些历史运行使用相同 benchmark 的全量 mean@8。设置核实发现：SDPO/GRPO四阶段取文件前3000行，而历史SVC在Science/Tool/Code随机选3000行且data.seed=None；前三阶段的Git版本亦不同。因此它们不是仅SVC开关变化的配对实验，不能将差值全部归因于SVC。GRPO 的格式与奖励问题也需另行分析。

## Science 重采样：126005 → 152356

Science 从四学科以 seed=42 随机选 3000 条；SDPO-SVC 从原主实验的 Math-SVC 模型出发。126005 完成训练但在 SVC 发布环节失败，152356 复用其 raw 模型完成 SVC 和测试，不是独立重复训练。该补测仅评估数学。

| 实验/阶段 | math | math500 | gpqa | sciknoweval | tooluse | livecodebench |
|---|---:|---:|---:|---:|---:|---:|
| SDPO 126004 | 11.25 | 64.75 | — | — | — | — |
| SDPO-SVC 152356 | 16.25 | 64.65 | — | — | — | — |

SVC 组 Math 高 5.00 pp，Math500 低 0.10 pp。两组起点分别为各自 Math 模型，属于整个训练链比较，不是同一 raw checkpoint 的单次 SVC 开关消融。

## Math warmup 与 SVC 对照

196419：Math warmup=0，无 SVC；196420：Math warmup=10，无 SVC；198314：Math warmup=0，有 SVC。三组 Science warmup=10，seed=42。198314 的来源记录包含与参考数据选择、命令及评分器的一致性检查；每次评估均在 SVC 后进行。

| 实验/阶段 | math | math500 | gpqa | sciknoweval | tooluse | livecodebench |
|---|---:|---:|---:|---:|---:|---:|
| 无SVC，Math w0 Math 后 | 42.08 | 75.78 | — | — | — | — |
| 无SVC，Math w0 Science 后 | 13.33 | 41.58 | 46.40 | 65.24 | — | — |
| 无SVC，Math w10 Math 后 | 43.33 | 76.98 | — | — | — | — |
| 无SVC，Math w10 Science 后 | 21.04 | 61.12 | 45.83 | 64.86 | — | — |
| SVC，Math w0 Math 后 | 42.50 | 77.05 | — | — | — | — |
| SVC，Math w0 Science 后 | 29.79 | 72.80 | 47.10 | 63.10 | — | — |

| 设置 | Math 下降 pp | Math500 下降 pp |
|---|---:|---:|
| 无 SVC，Math w0 | 28.75 | 34.20 |
| 无 SVC，Math w10 | 22.29 | 15.85 |
| SVC，Math w0 | 12.71 | 4.25 |

198314 的 SVC 后保留轨迹：

| 实验/阶段 | math | math500 | gpqa | sciknoweval | tooluse | livecodebench |
|---|---:|---:|---:|---:|---:|---:|
| after_math | 42.50 | 77.05 | — | — | — | — |
| science_step_10 | 39.38 | 74.15 | — | — | — | — |
| science_step_33 | 40.00 | 70.47 | — | — | — | — |
| science_step_66 | 34.79 | 74.55 | — | — | — | — |
| science_step_93 | 29.79 | 72.80 | 47.10 | 63.10 | — | — |

相对同为 Math w0 的无 SVC 组，最终 Math +16.46 pp、Math500 +31.23 pp、GPQA +0.69 pp、SciKnowEval −2.13 pp。这是当前记录中最清楚的 SVC 保留收益，但只有一个 seed，尚无跨 seed 统计显著性结论。

## 重跑、失败与缺失

- 120036：Math、Science 完成；Tool 在完成 86/93 step 后出现 Ray 节点健康检查失败，作业 FAILED，无有效 Tool/Code 边界结果。详细诊断见 docs/research_progress/120036_FAILURE_DIAGNOSIS.md。不能确定根因是 OOM。
- 122068、122109：从 114597 接续 Code 的尝试；122068 为 CANCELLED；最终使用成功完成的 123297。
- 126005：Science 训练完成后 SVC 发布失败；其有效补测由 152356 完成。
- outputs/sdpo_svc_cl_smoke 中有多个调试目录，本次未发现 *.metrics.json，不能列为性能实验。
- 本地早期 outputs/sdpo_svc_cl 没有指标文件。

## 全部 SVC 训练验证分数（辅助记录）

这些分数不代替上面的 SVC 后全量测试。早期 114597/120036 使用 mean@16；123297 使用 mean@8 的小样本训练验证。

| 实验/阶段 | math | math500 | gpqa | sciknoweval | tooluse | livecodebench |
|---|---:|---:|---:|---:|---:|---:|
| outputs/sdpo_svc_cl_try/114597/evaluation/SDPO-SVC-CL-01-math/93.metrics.json | 37.19 | 70.24 | — | — | — | — |
| outputs/sdpo_svc_cl_try/114597/evaluation/SDPO-SVC-CL-02-science/93.metrics.json | 15.52 | 63.25 | 43.12 | 65.21 | — | — |
| outputs/sdpo_svc_cl_try/114597/evaluation/SDPO-SVC-CL-03-tool/93.metrics.json | 10.94 | 58.14 | 37.25 | 64.63 | 54.60 | — |
| outputs/sdpo_svc_cl_try/120036/evaluation/SDPO-SVC-CL-01-math/93.metrics.json | 36.35 | 69.05 | — | — | — | — |
| outputs/sdpo_svc_cl_try/120036/evaluation/SDPO-SVC-CL-02-science/93.metrics.json | 14.27 | 61.49 | 41.24 | 67.84 | — | — |
| outputs/sdpo_svc_cl_try/123297/evaluation/SDPO-SVC-CL-04-code/93.metrics.json | 16.67 | 59.00 | 18.75 | 59.66 | 46.43 | 53.41 |

Science 重采样的 126005 训练中 valid（10% 题目，mean@8，SVC 前）：

| 实验/阶段 | math | math500 | gpqa | sciknoweval | tooluse | livecodebench |
|---|---:|---:|---:|---:|---:|---:|
| outputs/science_shuffle_restart/sdpo_svc/126005/evaluation/valid/33.metrics.json | 16.67 | 83.25 | 41.25 | 57.95 | — | — |
| outputs/science_shuffle_restart/sdpo_svc/126005/evaluation/valid/66.metrics.json | 29.17 | 78.00 | 41.25 | 63.92 | — | — |
| outputs/science_shuffle_restart/sdpo_svc/126005/evaluation/valid/93.metrics.json | 18.75 | 73.50 | 33.75 | 64.49 | — | — |

## 可追溯文件

- evidence.json：远端指标元信息及实验 provenance。
- all_scores.csv：本次找到的 SVC 与有关对照全部 65 个指标文件、234 条数据集分数，保留来源路径。
- run_checks.txt：日志关键行及 Slurm 状态。
- 唯一不可读来源记录为 SDPO 对照的 126086/provenance.json（空文件）；未将其作为有效对照。
