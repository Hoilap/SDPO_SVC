# ICML 2027 论文框架：SDPO on Continual Post-Training

> 材料来源：`SDPO+on+CL.pdf`（初步 draft）、`实验结果.csv`（四阶段主结果）、`~/SDPO-CL/outputs/*`（几何 / 谱 / 训练动力学分析）。
> 下文所有数字都已从 CSV 重新计算过，口径见 §8。标 **[TODO]** 的地方是投稿前必须补的实验或证明。

---

## 0. 一句话主张与标题

**主张（thesis）**：
把 on-policy self-distillation（SDPO）用于持续后训练时，问题出在**可塑性（plasticity）**，而不在**稳定性（stability）**。把步长控制住以后，SDPO 的遗忘和 GRPO 一样少（BWT −0.20 vs −0.15），但它学新任务明显慢。原因是 SDPO 的 self-teacher 信号很稠密，但缺少由 verifier 给出的对比信息（contrast）：它只知道“老师更喜欢什么”，不知道“环境拒绝了什么”。

**标题候选**
1. *Stable but Stuck: On-Policy Self-Distillation Fails Continual Post-Training Through Plasticity, Not Forgetting*（推荐）
2. *Forgetting Is Not the Bottleneck: A Plasticity-Centric View of Self-Distillation in Continual Post-Training*
3. *What the Environment Rejects: Restoring Plasticity in On-Policy Self-Distillation for Continual Learning*

**和已有工作的关系（ICML 审稿人最先问的问题）**
- 直接对话的对象是 *Denser ≠ Better*（arXiv:2607.01763）。它的结论是“SDPO 遗忘更多，dense 信号带来更大的参数漂移，GRPO 更稳定”。我们在**同一 benchmark 协议**（Math→Science→Tool→Code）下给出反证：控制步长或更新范数以后，两者遗忘相当，剩下的差距几乎全部是 plasticity。
- 机制分析参考 *Learning to Foresee*（arXiv:2605.11739）：OPD 很早就锁定了更新方向（foresight），RL 的谱尾部能量更大。我们在持续学习里重新解读这一点：单任务里“早锁定”是效率，到了预算有限的 CL 场景就变成可塑性上限（**foresight 还是 tunnel vision？**）。

---

## 1. 证据清单（全部来自现有实验）

### 1.1 主结果：四阶段 Math→Science→Tool→Code（Qwen3-4B-Instruct-2507，每阶段 50/50/50/20 步，mean@8）

最终阶段的准确率、Avg、Plasticity（各 benchmark 学完当下的得分取平均，即对角线均值）、BWT：

| 方法 | LR | AIME | M500 | GPQA | SKE | Tool | LCB | **Avg** | **Plast.** | **BWT** |
|---|---|---|---|---|---|---|---|---|---|---|
| GRPO | 1e-6 | 47.50 | 76.23 | 56.77 | 58.21 | 62.50 | 75.18 | **62.73** | **62.86** | −0.15 |
| SDPO | 1e-5 | 11.04 | 29.85 | 40.47 | 61.69 | 0.18 | 62.82 | 34.34 | 49.31 | **−17.96** |
| SDPO | 1e-6 | 43.33 | 72.65 | 54.86 | 58.29 | 58.46 | 53.09 | 56.78 | 56.95 | −0.20 |
| SDPO + SST | 1e-5 | 45.83 | 74.15 | 57.06 | 58.33 | 59.74 | 54.50 | 58.27 | 58.47 | −0.25 |
| SDPO + TailAdamW (γ=1.1) | 1e-6 | 47.70 | 74.10 | 56.12 | 58.81 | 57.35 | 54.50 | 58.10 | 57.99 | +0.13 |
| SDPO + \|A\|-weighting | 1e-6 | 42.50 | 70.62 | 51.83 | 59.07 | 57.35 | 53.62 | 55.83 | 57.97 | −2.57 |
| Seq-reward SDPO | 1e-6 | 47.50 | 73.60 | 48.88 | 59.47 | 52.02 | 59.19 | 56.78 | 56.72 | +0.07 |
| Seq-reward SDPO | 1e-5 | 训练崩溃（Math 阶段 AIME 0.00 / M500 0.10） | | | | | | — | — | — |
| RLCSD | 1e-6 | 45.42 | 77.30 | 57.07 | 58.73 | 62.87 | 55.31 | 59.45 | 58.62 | **+0.99** |
| **Negative hint SDPO** 🆕 | 1e-6 *(待确认)* | 44.17 | 74.13 | 60.23 | 60.74 | 57.90 | 74.60 | 61.96 | **63.04** | −1.29 |
| *TailAdamW（10/10/10/10 步）* | 1e-5 | 30.00 | 60.93 | 50.38 | 60.28 | 35.48 | 50.44 | 47.92 | 55.56 | −9.17 |
| *SDPO-SVC（93/50/93/93 步）* | 1e-5 | 18.12 | 30.78 | 45.83 | 61.87 | 12.50 | 42.69 | 35.30 | 51.72 | −19.71 |

**一个关键恒等式**（建议写进正文）：对 K 个 benchmark，最后一个 benchmark 没有后续阶段，所以

$$\text{Avg}_{\text{final}} = \text{Plast} + \tfrac{K-1}{K}\,\text{BWT}\qquad(K=6)$$

于是“和 GRPO 的差距”可以**精确拆成可塑性项与稳定性项**：

| 对比 GRPO | ΔAvg | Δ可塑性 | Δ稳定性 (5/6·ΔBWT) | 可塑性占比 |
|---|---|---|---|---|
| SDPO 1e-6 | 5.95 | 5.91 | 0.04 | **99%** |
| SDPO 1e-5 | 28.39 | 13.55 | 14.84 | 48% |
| SDPO+SST 1e-5 | 4.46 | 4.39 | 0.08 | 98% |
| Seq-reward 1e-6 | 5.95 | 6.14 | −0.18 | >100% |
| \|A\|-weighting 1e-6 | 6.90 | 4.89 | 2.01 | 71% |
| TailAdamW 1e-6 | 4.63 | 4.87 | −0.23 | >100% |
| RLCSD 1e-6 | 3.28 | 4.24 | −0.95 | >100% |
| **Negative hint** 🆕 | 0.77 | **−0.18** | 0.95 | <0%（剩余差距全部来自稳定性） |

→ 这张表是 **Finding 1 的核心证据**：只要步长合理，SDPO 家族和 GRPO 的差距 ≈ 100% 来自可塑性。
→ Negative hint 是第一个反过来的例子：可塑性追平甚至略超 GRPO，剩下 0.77 分差距全部来自稳定性（BWT −1.29）。详见 §1.6。

> [!WARNING]
> 可塑性差距有 62% 来自 Code（LCB 对角线：GRPO 75.18，SDPO-1e-6 53.09）。去掉 LCB 后，可塑性差距从 5.91 降到 2.68，RLCSD 能补回其中 59%（剩 1.11）。**[TODO-P0]** 核对 GRPO 的 LCB 分数是否和其他方法用同一套 strict scorer（仓库里有 lenient 重评的提交记录）。如果是口径问题，Finding 1 仍然成立（稳定性差距照样 ≈ 0），但可塑性差距的量级要改写。
> 🆕 Negative hint SDPO 的 LCB 达到 74.60（GRPO 75.18）。**只要它和其他 SDPO run 用的是同一个 scorer**，就说明 LCB 上的差距可以靠改变学习信号补回来，不是 GRPO 独有的打分口径问题。这一点需要和 P0 的口径核对一起确认。

### 1.2 漂移幅度指标解释不了结果（Math 阶段，相对基座）

| 检查点 | 方法 | ‖ΔW‖_F | AIME | M500 |
|---|---|---|---|---|
| 668499 | GRPO 1e-6 | 0.4590 | 48.13 | 76.38 |
| 669355 | SDPO 1e-6 | 0.4693 | 44.58 | 74.83 |
| 668980 | SDPO 1e-5 | 3.0817 | 45.83 | 76.38 |
| 674031 | SDPO+SST 1e-5 | 0.4366 | 44.58 | 74.90 |

- GRPO 和 SDPO-1e-6 的更新**范数几乎相同**（0.459 vs 0.469），但更新的**主子空间几乎正交**：Top-1/8/32/64/全量相似度分别为 0.022/0.019/0.021/0.019/0.012；GRPO×SDPO-1e-5 为 0.045/0.054/0.046/0.042/0.024。
- GRPO 与 SDPO-1e-6 更新的最小主角只有 3.2°（free fraction 都约 0.6%，两者都落在基座的主子空间附近）；SST 与两者的主角约 85°（`grpo_sst_math_similarity_20261128`）。
- **Science 阶段的数学遗忘 vs 更新范数**（`math_forgetting_spectral_screen_20261126`）：

| 方法 | Sci LR | Math 遗忘 (pp) | ‖ΔW_sci‖_F | protected-touch p99 能量 | rank-weighted overlap |
|---|---|---|---|---|---|
| GRPO | 1e-6 | 0.07 | 0.26 | 99.1% | 1.00 |
| SDPO | 1e-6 | 1.23 | 0.52 | 99.1% | 1.01 |
| SDPO+SST | 1e-5 | 0.56 | 0.75 | **31.4%** | **0.30** |
| SDPO | 1e-5 | 7.12 | 3.77 | 99.4% | 1.10 |

→ SST 的更新范数比 SDPO-1e-6 大（0.75 vs 0.52），遗忘却更少（0.56 vs 1.23）。**范数不能预测遗忘，更新方向和受保护子空间的重叠才能**。这一点用来反驳 NSS / 范数漂移类指标。

### 1.3 训练动力学：方向“早锁定”（Science10 vs Science50，21 个矩阵，层 0/17/35）

| 方法 | Sci LR | rank-1 | rank-8 | rank-32 | rank-64 |
|---|---|---|---|---|---|
| Dense JS SDPO | 1e-6 | 0.701 | 0.686 | 0.690 | 0.682 |
| SDPO-SST | 1e-5 | 0.561 | 0.682 | 0.673 | 0.673 |
| TailAdamW SDPO | 1e-5 | 0.255 | 0.226 | 0.210 | 0.212 |
| GRPO | 1e-6 | −0.006 | 0.014 | 0.002 | −0.002 |
| Seq-reward SDPO | 1e-6 | 0.026 | 0.000 | −0.003 | −0.007 |

图：`figures/science_update_alignment.pdf`（已复制进论文目录）。

### 1.4 训练奖励（阶段内可塑性的直接证据，`training_rewards_20261205`）

| 方法 (LR) | Math 前5→后10 | Science 前5→后10 |
|---|---|---|
| GRPO (1e-6) | 0.005 → 0.080 | 0.294 → 0.478 |
| SDPO (1e-6) | 0.011 → 0.018 | 0.289 → 0.399 |
| SDPO (1e-5) | 0.013 → 0.116 | 0.284 → 0.418 |
| RLCSD (1e-6) | 0.008 → 0.006 | 0.302 → **0.520** |
| \|A\|-weighting (1e-6) | 0.008 → 0.013 | 0.303 → 0.412 |
| Seq-reward (1e-6) | 0.003 → 0.006 | 0.303 → **0.200（下降）** |
| SST (1e-5) | 0.005 → 0.010 | 0.308 → 0.377 |

图：`figures/four_domain_training_rewards.png`。

### 1.5 更新的有效秩与可塑性（`effective_rank_plasticity_20261210`，证据偏弱，放分析节或附录）

- 同为 LR 1e-6 的 5 个四阶段 run：Math 阶段更新的能量有效秩与可塑性的 Pearson 0.66 / Spearman 0.50（n=5）。
- 可塑性最高的两种方法有效秩也最高：GRPO 334、RLCSD 335；SDPO 232、Seq-reward 260、TailAdamW 198。
- 不分 LR 合并后相关性变成负的（受 LR 混杂）；SST 的有效秩只有 13.5（更新被约束在 1% 的 free subspace），但可塑性不低。这两点必须如实写成 caveat。
- Code 阶段：本阶段更新的有效秩与 LCB 正相关（draft 第 5 页的散点图，n=5）。

### 1.6 🆕 Negative hint SDPO：KL(πS‖πTc) − KL(πS‖πTw)

**设置**：拉向“以正确兄弟 rollout 为 hint”的 teacher πTc，同时推离“以 verifier 判错的兄弟 rollout 为 hint”的 teacher πTw。没有 GRPO 优势锚定，没有 tanh 截断。四阶段 50/50/50/20。**[待确认]** LR（暂按 1e-6 记）、负 hint 个数、teacher 是否 EMA、有无截断或 IS clip、job ID、seed。

**下三角准确率矩阵**（mean@8）：

| 阶段后 | AIME | M500 | GPQA | SKE | Tool | LCB |
|---|---|---|---|---|---|---|
| Math | 45.42 | 75.45 | — | — | — | — |
| Science | 45.21 | 74.98 | 60.42 | 61.69 | — | — |
| Tool | 44.17 | 73.75 | 58.78 | 61.64 | 60.66 | — |
| Code | 44.17 | 74.13 | 60.23 | 60.74 | 57.90 | 74.60 |

**汇总**：Avg 61.96 ｜ Plast 63.04 ｜ BWT −1.29（恒等式核对：63.04 + 5/6 × (−1.294) = 61.96 ✓）

**逐 benchmark 遗忘（最终 − 学完当下）**：AIME −1.25，M500 −1.32，GPQA −0.19，SKE −0.95，Tool **−2.76**。遗忘主要来自 Code 阶段之后 Tool 的下降，其次是 Math。

**对角线（学完当下）减 GRPO**：AIME −2.71，M500 −0.93，GPQA **+3.97**，SKE **+1.90**，Tool −0.55，LCB −0.58。Science 明显更强，Math 偏弱。不计 LCB 时可塑性为 60.73，GRPO 为 60.39，仍然略高。

**和其他方法比较**（恒等式分解：ΔAvg = ΔPlast + Δ稳定性）：

| Negative hint 对比 | ΔAvg | ΔPlast | Δ稳定性 (5/6·ΔBWT) |
|---|---|---|---|
| vs SDPO 1e-6 | +5.18 | **+6.09** | −0.91 |
| vs RLCSD | +2.51 | +4.42 | −1.90 |
| vs GRPO | −0.77 | +0.18 | −0.95 |

- 补回了 SDPO→GRPO 最终平均分差距的 **87%**，可塑性差距补回了 103%。
- **它和 RLCSD 构成一条取舍曲线**：不截断、不锚定的对比 → 可塑性最高；用 tanh 截断并锚定到 GRPO 优势的对比（RLCSD）→ BWT 最好。
- 检索摘要称，RLCSD 在单任务实验里发现去掉 verifier/RL 锚定会掉点。我们在持续学习里看到的是：去掉锚定后**可塑性反而更高**，代价是稳定性。这是一条和已有单任务结论不同的新证据（**[TODO]** 读 RLCSD 原文的消融部分核实）。

**推导（可写成命题 3）**：两个 KL 相减时 student 的熵项抵消，

$$\mathrm{KL}(\pi_S\|\pi_{T_c})-\mathrm{KL}(\pi_S\|\pi_{T_w})=\mathbb{E}_{\pi_S}\big[\log\pi_{T_w}-\log\pi_{T_c}\big]$$

所以最小化它等价于用稠密 token 奖励 $c=\log\pi_{T_c}-\log\pi_{T_w}$ 做强化学习，目标中没有熵项。这解释了它为什么在动力学上更像 GRPO。也要提防熵坍缩（**[TODO]** 熵曲线和 1e-5 压力测试）。

**SDPO 信号的三项拆分**（引入无关题 hint 下的 teacher πT_rand 作参照）：

$$\log\pi_{T_c}-\log\pi_S=\underbrace{(\log\pi_{T_c}-\log\pi_{T_w})}_{\text{对错对比}}+\underbrace{(\log\pi_{T_w}-\log\pi_{T_{\text{rand}}})}_{\text{错误答案内容}}+\underbrace{(\log\pi_{T_{\text{rand}}}-\log\pi_S)}_{\text{上下文 / 格式漂移}}$$

- 注意：只有 πTw − πS 这一项**不能**直接称为“与对错无关”，因为它还包含错误答案本身的内容；与对错无关的是第三项。
- 可检验的预测：第三项是 bias–variance 框架里“偏差”的主要来源，也是“方向早锁定”的来源，它的 Science10 vs 50 方向余弦应该很高；只保留第一项后余弦应该下降。

**定位和撞车风险**（详见 [related_work_NSD.md](related_work_NSD.md)）：
- **方法层面和 RLCSD 高度重合**（正确 hint 对比错误 hint）。正文写成“contrastive self-distillation（cf. RLCSD）的无锚定变体”，**不能**作为方法贡献。
- NSD（arXiv:2609.11699）是“只推、无标签、自编造负 teacher + 启发式门控”的另一条路线，不算撞车。KL 相减的形式里，两个 teacher 共有的部分天然抵消，相当于**不用启发式也有门控**，这一点可以主张，但需要统计验证。
- **可以主张的新东西**：(i) 持续学习场景下第一个可塑性追平 GRPO 的 SDPO 变体；(ii) 熵项抵消的推导和三项拆分，把“偏差”落到实处；(iii) 揭示了“截断 / 锚定 vs 可塑性 / 稳定性”的取舍，和 RLCSD 的单任务结论不同。

---

## 2. 故事线（Claim → Evidence）

```mermaid
flowchart TD
  A["Prior belief: SDPO forgets more than GRPO (Denser != Better)"] --> B["F1: Forgetting is a step-size artifact; at matched norm, BWT ~ GRPO; gap ~100% plasticity"]
  B --> C["F2: Drift magnitude (norm, NSS) cannot explain either forgetting or plasticity; direction/subspace does"]
  C --> D["F3: Dense self-distillation commits early to one direction (cos 0.69 vs 0.01)"]
  D --> E["F4: Component analysis over 3 axes: granularity / env-negative feedback / centering"]
  E --> F["Granularity alone: no gain; centering alone: + plasticity but - stability; verifier contrast: unanchored (negative hint) matches GRPO plasticity, anchored (RLCSD) gives positive BWT"]
  F --> G["Practical guidance for continual self-distillation"]
```

**四条 Findings（建议在 Intro 里用粗体列出）**
1. **F1 · 稳定性不是瓶颈。** 1e-5 下 SDPO 的灾难性遗忘（BWT −17.96）是步长问题。更新范数和 GRPO 对齐后（0.469 vs 0.459），BWT 为 −0.20 vs −0.15，与 GRPO 的最终差距有 99% 来自可塑性。
2. **F2 · 漂移幅度是错误的诊断量。** 范数相同的两个更新，主子空间可以几乎正交，下游表现也不同；SST 更新范数更大，遗忘反而更少。决定遗忘的是更新与受保护子空间的重叠，而不是幅度。
3. **F3 · Dense 自蒸馏会早锁定方向。** SDPO 前 10 步的更新与 50 步更新的余弦约 0.69，GRPO 约 0.01。self-teacher 很早就定下了方向，后续步数主要在这个方向上放大幅度。
4. **F4 · 补回可塑性的关键是 verifier 给出的对比信号，而不是信号粒度。** 把 dense 信号换成序列级信号，方向早锁定被打破，但没有带来可塑性；|A| 组内加权提升了可塑性，却损失了稳定性；🆕 加入 verifier 判错的负 hint 做对比（KL(πS‖πTc) − KL(πS‖πTw)）后，可塑性 63.04，**追平 GRPO**（62.86），最终平均分补回 87% 的差距；再加上 GRPO 优势锚定和截断（RLCSD），BWT 变为正（+0.99），但可塑性降到 58.62。对比信号注入的方式决定了它落在可塑性和稳定性之间的哪个位置。

---

## 3. 论文结构（8 页正文预算）

| 节 | 标题 | 页数 | 主要图表 |
|---|---|---|---|
| 1 | Introduction | 1.0 | Fig. 1 teaser：Plasticity–BWT 平面（pgfplots，已写进 tex） |
| 2 | Background & Setup | 1.0 | Table 1：方法分解（3 个轴） |
| 3 | Stability Is Not the Bottleneck | 1.25 | Table 2：主结果 + 恒等式分解 |
| 4 | Drift Magnitude Is the Wrong Diagnostic | 1.0 | Table 3：范数 / 子空间相似度；Table 4：遗忘 vs 保护子空间 |
| 5 | Why Is SDPO Less Plastic? | 2.0 | Fig. 2：方向对齐；Fig. 3：训练奖励；Table 5：组件消融 |
| 6 | Practical Guidance | 0.5 | 6 条 recipe |
| 7 | Related Work | 0.75 | — |
| 8 | Limitations & Conclusion | 0.5 | — |
| App. | A 训练细节；B 全部下三角矩阵；C 漂移八项指标定义；D 命题证明；E 补充分析（有效秩、尾部能量） | 不限 | |

### §1 Introduction（段落规划）
1. **背景**：持续后训练要求一个模型依次习得数学、科学、工具、代码等能力。RLVR（GRPO）是主流；SDPO / OPSD 用 feedback 条件下的自身作为老师，提供 dense token 级信号，单任务上样本效率更高。
2. **已有结论**：*Denser ≠ Better* 认为 dense 自蒸馏放大了参数漂移和遗忘，所以不适合 CL。社区由此形成默认看法：SDPO 的问题在稳定性。
3. **我们的问题**：CL 的表现由可塑性和稳定性共同决定。这个“稳定性”诊断经得起控制步长的检验吗？
4. **发现概述**：四条 Findings（见 §2）。
5. **贡献列表**：
   - (i) 把最终表现精确拆成可塑性项与稳定性项的评测视角，并在控制步长的四阶段 benchmark 上纠正“SDPO 遗忘更多”的结论；
   - (ii) 证明幅度型漂移指标（范数 / NSS）不足以诊断问题，提出方向型诊断（阶段内早-晚对齐、跨方法子空间相似度、受保护子空间重叠）；
   - (iii) 沿信号粒度、环境负反馈、组内中心化三个轴做可插拔的受控消融，定位出 verifier 对比是补回可塑性的关键成分；
   - (iv) 给出持续自蒸馏的实践指南。
6. **Fig. 1**：x 轴 BWT，y 轴可塑性。SDPO 从 1e-5 到 1e-6 主要沿稳定性轴移动；各种干预主要沿可塑性轴移动；GRPO 在右上角。

### §2 Background & Setup
- **2.1 问题形式化**：准确率矩阵 $a_{t,j}$（学完阶段 t 后在 benchmark j 上的得分）；Avg、Plast $=\frac1K\sum_j a_{s(j),j}$、BWT $=\frac{1}{K-1}\sum_{j<K}(a_{T,j}-a_{s(j),j})$；恒等式 $\text{Avg}=\text{Plast}+\frac{K-1}{K}\text{BWT}$。
- **2.2 GRPO 与 SDPO 的目标函数**：GRPO 是组内中心化的序列级 advantage + PPO clip；SDPO 是对 feedback 条件化的 EMA self-teacher 做 top-k(100)+tail 的 JS(α=0.5) 逐 token 蒸馏。
- **2.3 三个机制轴（Table 1）**：

| | 环境验证 | 环境负信息回传 | 信号粒度 | 组内中心化 | 可塑性 |
|---|---|---|---|---|---|
| GRPO | ✓ | ✓ | 序列（稀疏） | ✓ | 强 |
| SDPO | ✓ | ✗ | token（稠密） | ✗ | 弱 |
| Seq-reward SDPO | ✓ | ✗ | **序列** | ✗ | |
| \|A\|-weighted SDPO | ✓ | 部分（权重） | token | **✓（权重）** | |
| 🆕 Negative hint SDPO | ✓ | **✓（负 hint，对比）** | token | ✗ | **强（63.04）** |
| RLCSD | ✓ | **✓（负 hint）** | 序列 + token 残差 | ✓ | 中（58.62） |
| TailAdamW / SST | 优化器 / 谱层面的干预，作为正交对照 | | | | |

- **2.4 Benchmark**：Qwen3-4B-Instruct-2507，全参数，4×GPU；Math（DAPO-Math-17k）→ Science（SciKnowEval）→ ToolUse → Code（Dolci-Think-RL-7B）；每阶段 50/50/50/20 个 optimizer step，batch 32，rollout n=4，prompt/response 2048/2048，AdamW，constant LR，无 warmup，seed 42。评测：AIME24+25、MATH-500、GPQA-Diamond、SciKnowEval、ToolUse、LiveCodeBench v6，mean@8，T=0.6，top-p=0.95，最长 8192。

### §3 Stability Is Not the Bottleneck（F1）
- Table 2 主结果 + 分解列（ΔPlast / ΔStab）。
- 段落 1：1e-5 → 1e-6 让 BWT 从 −17.96 变成 −0.20，可塑性从 49.31 升到 56.95（1e-5 下 Tool 的对角线直接是 0，说明高 LR 连可塑性也一起破坏了）。
- 段落 2：norm-matched 对比（0.469 vs 0.459），差距的 99% 是可塑性。
- 段落 3：分解到 benchmark 层面，看可塑性差距的来源（Code > Tool > AIME），并结合训练奖励曲线（SDPO-1e-6 在 Math 上几乎不涨）。
- 段落 4：回应 *Denser ≠ Better*。它的观察是在偏大的步长下得到的，“dense 导致遗忘”与“步长导致遗忘”被混在了一起。**[TODO-P0]** 用 GRPO 1e-5 做对称对照。

### §4 Drift Magnitude Is the Wrong Diagnostic（F2）
- Table 3：更新范数 + Top-k 主成分相似度。
- Table 4：Science 阶段的数学遗忘 vs ‖ΔW‖ vs 受保护子空间触碰能量 / rank-weighted overlap。
- 结论：遗忘取决于更新是否进入基座的主子空间（SST 把 protected-touch 能量从 99% 压到 31%，遗忘随之从 7.1 降到 0.56 pp），而不是 ‖ΔW‖。GRPO 与 SDPO-1e-6 都在触碰主子空间，所以两者遗忘都小靠的是范数小。真正区分它们的是**学到了什么**（可塑性），而这一点范数指标看不出来。
- 附录 C 给出八项漂移指标的完整定义与数值。

### §5 Why Is SDPO Less Plastic?（F3 + F4，正文核心）
- **5.1 方向早锁定**（Fig. 2）：Dense SDPO 和 SST 都在 0.68 左右（SST 只改变更新落在哪个子空间，没有改变学习信号，所以照样早锁定）；TailAdamW 0.23；GRPO 和 Seq-reward 约 0。
  - 解读：dense 蒸馏的目标由 self-teacher 定义，信噪比高、方向自洽，所以很快锁定。单任务里这是 OPD 的“foresight”；在每阶段预算很小的 CL 里，如果锁定的方向本身不对，后面的步数只会放大一个次优方向。
  - **命题 1（对齐度反映梯度信噪比，附录 D 已给证明草稿）**：Science10 和 Science50 是**从同一个 Math 检查点出发的两个独立 run**。设每步 $g_t=\bar g+\xi_t$，信噪比 $\rho=\|\bar g\|^2/\sigma^2$。高维极限下 $\cos(S_k,S'_T)\to\sqrt{kT}\rho/\sqrt{(k\rho+1)(T\rho+1)}$，随 $\rho$ 单调增。代入 $k=10,T=50$：SDPO 的 $\rho\approx0.12$，GRPO 的 $\rho\approx6\times10^{-4}$。
  - **Bias–variance 框架（正文核心论点）**：SDPO 信号**精确但有偏**（$\bar g$ 指向 teacher 偏好的分布，未必是新任务 reward 上升的方向）；GRPO 信号**嘈杂但锚定 verifier**。由此给出两个可检验的预测：只降方差（或只打破锁定）救不了可塑性（→ seq-reward 验证）；向 verifier 方向减小偏差才有效（→ RLCSD 验证）。
- **5.2 打破早锁定并不够：Seq-reward SDPO**：序列化之后方向对齐 ≈ 0，和 GRPO 一样，但可塑性没有提升（56.72），Science 训练奖励甚至下降（0.30→0.20）。
  - 机制：$R_i=-\overline{D}_i\le0$ 恒为负且没有中心化，等于对所有采样 token 做加权 unlikelihood，梯度方差大，而且系统性地降低采样概率。1e-5 下直接崩溃（AIME 0.00）。
  - **命题 2（未中心化负奖励的步长敏感性）[TODO-证明]**：用 $R\le0$、无 baseline 的 REINFORCE 估计器，熵单调上升，稳定步长上界 ∝ $1/(\mathbb E|R|\cdot\text{Var})$；加上组内中心化后上界与 $\mathbb E|R|$ 无关。
  - 结论：GRPO 的方向“不锁定”来自**有信息的对比**，而 seq-reward 的不锁定只是噪声。
- **5.3 中心化与环境负信息（Table 5）**：
  - |A|-weighting（只加组内中心化权重）：可塑性 +1.02，BWT −2.37（更激进，也更容易遗忘）。
  - 🆕 **Negative hint SDPO（只加环境负信息，单变量对照）**：可塑性 +6.09，BWT −1.09，Avg +5.18（均相对 SDPO 1e-6）；可塑性 63.04，追平 GRPO。用命题 3（熵项抵消 → 等价于以对比为奖励的稠密 RL）和三项拆分解释。**这是 §5.3 的亮点**，验证了 bias–variance 框架的第二个预测。
  - RLCSD（环境负 hint + 中心化 + 序列骨架加 token 残差）：可塑性 +1.67，BWT +1.19，Avg +2.67；Science 训练奖励 0.52，所有方法里最高，超过 GRPO 的 0.48。和 negative hint 对比可以看出：**锚定和截断换来了稳定性，代价是可塑性**。
  - 建议的“拉 / 推”完整拆解：只拉 = SDPO；只推 ≈ NSD 式（**[TODO]** 补跑 +KL(πS‖πTw) 单项）；拉推都有 = negative hint；再加锚定 = RLCSD。
  - TailAdamW（模仿 RL 的谱尾部能量，γ=1.1）：可塑性 +1.04，BWT +0.33；方向对齐降到 0.23。是一个“几何上向 GRPO 靠拢”的干预，效果中等。
  - SST（1e-5）：稳定性完全修复（−17.96 → −0.25），可塑性 58.47。说明在高 LR 下谱约束可以替代小步长，但它不改变方向锁定（0.68），可塑性也没有超过 RLCSD。
- **5.4 有效秩 [弱证据，可下放附录]**：同 LR 下有效秩越高可塑性越高（GRPO / RLCSD ≈ 335 > SDPO 232）；Code 阶段也有类似趋势。写清楚 n=5 和 SST 例外。

### §6 Practical Guidance
1. **先调步长，再下结论**：报告 SDPO 的 CL 结果时同时报告 ‖ΔW‖，在 norm-matched 的条件下和 RL 比较。
2. **分开报告 Plast 与 BWT**，并给出恒等式分解，不要只看最终平均。
3. **不要用范数 / NSS 当遗忘代理**，改看更新与基座主子空间的重叠（protected-touch energy）。
4. **需要高 LR 时加谱约束（SST）**，它是小步长的廉价替代，但不会提升可塑性。
5. **要提升可塑性，就用 verifier 判错的负 hint 做对比**（KL(πS‖πTc) − KL(πS‖πTw)），而不是改信号粒度。追求学得多，用不截断的对比（可塑性追平 GRPO）；追求遗忘少，用截断并锚定到 verifier 优势的形式（RLCSD，BWT 为正）。
6. **散度构造出来的序列奖励必须中心化**，否则高 LR 下必然崩溃。

### §7 Related Work（三段）
- 持续学习与可塑性丧失：EWC、GEM（BWT 定义）、loss of plasticity（Dohare et al. 2024；Lyle et al. 2023）；LLM 持续后训练。
- RLVR 与遗忘：GRPO、RL's Razor、RL 只更新小子网络、on-policy 数据缓解遗忘；*Denser ≠ Better*。
- On-policy (self-)distillation：GKD、SDPO、OPSD、RLCSD、NSD（2609.11699，只推的负自蒸馏）；更新谱分析（*Learning to Foresee* 的尾部能量、SST 子空间约束、有效秩）。

### §8 Limitations & Conclusion
- 单模型（4B）、单任务顺序、主要是单 seed；Code 阶段只有 20 步；LCB 口径待核对。
- 结论：SDPO 在 CL 中是 *stable but stuck*；可塑性才是下一步的优化目标；verifier 对比是有效的方向。

---

## 4. Abstract 草稿（英文）

> [!NOTE]
> 🆕 下面这一版已按 negative hint 的结果改写了最后两句；**tex 里的 abstract 还是旧版**，尚未同步。

> On-policy self-distillation (SDPO) turns environment feedback into dense token-level supervision and is increasingly considered for continual post-training of LLMs. Recent work concludes that dense self-distillation is ill-suited for this setting because it induces large parameter drift and catastrophic forgetting. We revisit this conclusion on a four-stage Math→Science→Tool→Code curriculum and find that forgetting is largely a step-size artifact: at a matched update norm, SDPO forgets no more than GRPO (BWT −0.20 vs. −0.15), and 99% of its final-performance gap is explained by lower plasticity. Drift-magnitude metrics cannot explain this gap. Updates with equal norms occupy nearly orthogonal subspaces, and an update with a larger norm can forget less when it avoids protected directions. Analyzing training dynamics, we show that dense self-distillation commits to an update direction early (early–final cosine 0.69 vs. 0.01 for GRPO). Controlled interventions along three axes (signal granularity, group centering, and environment-negative feedback) show that granularity alone does not help, whereas contrasting the self-teacher under verified-correct and verified-incorrect hints closes 87% of the gap and matches GRPO's plasticity. Anchoring this contrast to the verifier advantage trades plasticity for positive backward transfer. We distill these findings into practical guidance for continual self-distillation.

---

## 5. 投稿前必须补的实验（按优先级）

| 优先级 | 实验 | 目的 | 对应 Claim |
|---|---|---|---|
| **P0** | GRPO @ 1e-5 四阶段 | 对称对照：步长对 GRPO 也会造成遗忘吗？GRPO 的可塑性会更高吗？ | F1 |
| **P0** | 核对 GRPO LCB 75.18 的 scorer 口径（strict vs lenient） | 可塑性差距的 62% 来自 LCB | F1 |
| **P0** | 主表 ≥3 seeds（至少 GRPO / SDPO-1e-6 / SST / RLCSD） | 目前除 SDPO-1e-5 的 Tool/Code（seed 43）外都是单 seed | 全部 |
| **P0** | 用同一协议评测基座（取代 CSV 里的“论文数据”行） | 计算 FWT、确认可塑性的绝对水平 | F1 |
| P1 | 核实 TailAdamW-1e-6（676907）的步数：CSV 写 10/10/10/10，输出目录写 m50-s50-t50-c20 | 消融是否同预算 | F4 |
| P1 | SST @ 1e-6、RLCSD @ 1e-5 | 补齐 LR×方法网格 | F4 |
| P1 | RLCSD / \|A\|-weighting / SDPO-1e-5 的 Science10-vs-50 方向对齐 | F3 与 F4 打通（预期 RLCSD 介于两类之间） | F3 |
| P1 | 从 Math-50 重跑 TailAdamW 的 Science10（现有的 674056 从 Math-10 出发，和 Science50 的起点不同） | Fig. 2 的可比性 | F3 |
| ~~P1~~ ✅ | ~~Negative-hint-only SDPO~~ **已完成**：Avg 61.96 / Plast 63.04 / BWT −1.29 | 把“环境负信息”从 RLCSD 的“中心化”中单独拆出来 | F4 |
| **P0** 🆕 | Negative hint ≥3 seeds | 可塑性只比 GRPO 高 0.18，单 seed 撑不起“超过”，目前只能写“追平” | F4 |
| P1 🆕 | Negative hint 的 ‖ΔW‖、Science10 vs 50 方向余弦、有效秩、熵曲线 | 接上 F2 / F3；检验三项拆分的预测；排查熵坍缩 | F3 / F4 |
| P1 🆕 | 只推对照：+KL(πS‖πTw) 单项 | 补齐“只拉 / 只推 / 拉推都有 / 加锚定”四臂 | F4 |
| P1 🆕 | Negative hint @ 1e-5 | 没有熵项，检验高步长下是否坍缩 | F4 |
| P2 🆕 | 三项拆分的实测（引入 πT_rand），统计对比信号在功能词与推理关键 token 上的分布 | 支撑命题 3 和“天然门控”的说法 | F4 |
| P2 🆕 | NSD 式自编造负 teacher 作为基线 | 说明 verifier 给出的真实负样本优于自编造的负样本 | F4 |
| P1 | 全部 run 的八项漂移指标表（附录 C） | F2 的系统性证据 | F2 |
| P2 | 第二个模型（Qwen3-1.7B 或 8B） + 一个反向任务顺序 | 泛化性 | 全部 |
| P2 | 命题 1 / 2 的形式化证明 + 小规模 toy 验证 | 理论支撑 | F3 / F4 |
| P2 | 等预算 / 等范数的“step-budget sweep”（10/25/50 步） | 区分“学得慢”和“学不会” | F3 |

---

## 6. 审稿风险预判与应对

| 风险 | 应对 |
|---|---|
| “只是调了个 LR，novelty 不够” | 强调三层贡献：评测视角（恒等式分解 + norm-matched）、诊断工具（方向型指标）、机制消融（三个轴），以及 RLCSD 这一正面结果。 |
| “单 seed / 单模型” | P0 补 seed；P2 补模型；正文报告 ±std。 |
| “GRPO 仍然最好，SDPO 有什么意义” | SDPO 的优势在单任务样本效率和 rich feedback。我们说明 CL 里该补什么（verifier 对比）：negative hint 的可塑性已追平 GRPO，RLCSD 的 BWT 已经超过 GRPO。 |
| 🆕 “negative hint 就是 RLCSD / NSD” | 承认方法重合，不作为方法贡献；贡献在持续学习里的新证据（可塑性追平 GRPO、锚定的取舍和单任务结论相反）以及熵抵消推导和三项拆分。 |
| “有效秩相关性弱” | 放附录或明确标为 suggestive；正文只用方向对齐和子空间指标。 |
| “LCB 口径” | P0 核对，附录给 scorer 说明。 |
| “Code 只有 20 步” | 说明这是为了模拟小预算场景，并且这恰好是最能暴露可塑性差异的阶段；P2 做 step sweep。 |

---

## 7. 文件对照（证据位置）

| 内容 | 路径 |
|---|---|
| 主结果 | `icml2027/实验结果.csv` |
| 方向对齐图 / 数据 | `SDPO-CL/outputs/science_direction_paper_figure_20261205/` → `icml2027/figures/science_update_alignment.pdf` |
| 训练奖励 | `SDPO-CL/outputs/training_rewards_20261205/` → `icml2027/figures/four_domain_training_rewards.png` |
| 有效秩相关性 | `SDPO-CL/outputs/effective_rank_plasticity_20261210/` |
| 遗忘谱筛查 | `SDPO-CL/outputs/math_forgetting_spectral_screen_20261126/` |
| GRPO/SST/SDPO 子空间界 | `SDPO-CL/outputs/grpo_sst_math_similarity_20261128/` |
| SST/GRPO 共有特征 | `SDPO-CL/outputs/sst_grpo_shared_features_20261126/` |
| 🆕 Negative hint 结果 | 用户提供（2026-12-18）；**[TODO]** 补 job ID 和输出路径，并写入 `实验结果.csv` |
| 🆕 NSD 调研 | `icml2027/related_work_NSD.md` |
| 方法实现 | `SDPO-CL/verl/trainer/ppo/rlcsd.py`、`sdpo_group.py`；`experiments/continual/SDPO_REWARD_GRANULARITY.md`、`SDPO_SST_REFRESH10.md`、`MATH_TAIL_UPDATE.md` |

## 8. 指标口径

- 6 个 benchmark：AIME(24+25)、MATH-500、GPQA-D、SciKnowEval、ToolUse、LCB-v6；分属 4 个 domain。
- Avg = 最终阶段 6 个 benchmark 的均值；Plast = 各 benchmark 学完当下的得分均值（对角线）；BWT = 前 5 个 benchmark 的（最终 − 学完当下）均值。
- 恒等式 Avg = Plast + (5/6)·BWT 对 CSV 中所有完整 run 都精确成立，已逐一核对。
- 注意：CSV 里的 `domain_avg` 列与按 domain 等权重新计算的结果略有出入（GRPO：64.08 vs 64.26），论文统一用 benchmark 等权口径。
