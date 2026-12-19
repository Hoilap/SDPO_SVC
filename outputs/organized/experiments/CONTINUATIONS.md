# 四阶段实验续训记录

`stages.tsv` 按阶段记录实际作业号及 sysu-login 上相对仓库 `outputs/` 的产物路径。实验目录中的 `run-<job-id>` 和阶段入口可直接打开对应的 checkpoint、评测及日志。

- **668901**，standard SDPO，LR `1e-5`，warmup 0。计划为 Math 50 → Science 50 → Tool 50 → Code 20。Math 50 已训练并导出，随后首次评测因命令参数错误退出。完整作业目录归到 `run-668901/`。[668901 阶段表](sdpo/lr1e-5__w0__m50-50-50-20/sdpo-full-668901-lr1e-5-w0-m50-s50-t50-c20/stages.tsv)
- **668980 → 673964**。673964 的 `started.json` 和 `complete.json` 都将 668980 记为父作业，Tool 从 668980 的 Science 模型开始，随后完成 Code。两条实验在远端目录中可通过 `related-*` 互访。[668980 与 673964 阶段表](sdpo/m50-50-50-20/sdpo-668980+673964-m50-s50-t50-c20/stages.tsv)

| 作业 | 阶段来源 |
| --- | --- |
| `668499`、`668543` | [grpo 阶段表](grpo/lr1e-6__w0__m50-50-50-20/grpo-668499+668543-lr1e-6-w0-m50-s50-t50-c20/stages.tsv) |
| `678254`、`682002` | [sdpo 阶段表](sdpo/lr1e-6__m50-50-50-20/sdpo-seq-js-678254+682002-lr1e-6-m50-s50-t50-c20/stages.tsv) |
| `674056`、`675167` | [sdpo 阶段表](sdpo/m10-10-10-10__g1p1/sdpo-rescaling-674056+675167-g1.1-m10-s10-t10-c10/stages.tsv) |
| `668980`、`674650`、`676751` | [sdpo 阶段表](sdpo/m50-50-50-20/sdpo-668980+674650+676751-m50-s50-t50-c20-toolseed43-codeseed42/stages.tsv) |
| `676907`、`682257` | [sdpo 阶段表](sdpo/m50-50-50-20__g1p1/sdpo-tail-energy-676907+682257-g1.1-m50-s50-t50-c20/stages.tsv) |
| `579948`、`579949`、`588595` | [sdpo 阶段表](sdpo/w0/sdpo-a-group-579948+579949+588595-w0/stages.tsv) |
| `668542`、`668930` | [sdpo_lora 阶段表](sdpo_lora/lr1e-5__w0__m50-50-50-20__r64__a128/sdpo-lora-group-weights-668542+668930-lr1e-5-w0-r64-a128-m50-s50-t50-c20/stages.tsv) |
| `617153`、`667309`、`668503` | [sdpo_lora 阶段表](sdpo_lora/lr1e-5__w0__m93-50-93-20/sdpo-lora-617153+667309+668503-lr1e-5-w0-m93-s50-t93-c20/stages.tsv) |
| `617153+617492`、`617492` | [sdpo_lora 阶段表](sdpo_lora/lr1e-5__w0__m93-50-93-93/sdpo-svc-lora-617153+617492-lr1e-5-w0-m93-s50-t93-c93/stages.tsv) |
| `674031`、`674309` | [sdpo_sst 阶段表](sdpo_sst/m50-50-50-20/sdpo-sst-674031+674309-refresh10-p0.99-m50-s50-t50-c20/stages.tsv) |
| `114597`、`123297` | [sdpo_svc 阶段表](sdpo_svc/lr1e-5__w10__m93-93-93-93/sdpo-svc-114597+123297-lr1e-5-w10-m93-s93-t93-c93/stages.tsv) |
| `579948`、`579949+588594`、`588594` | [sdpo_svc 阶段表](sdpo_svc/w0/sdpo-svc-a-group-579948+579949+588594-w0/stages.tsv) |
| `579948`、`589464+589465`、`589465+592879` | [sdpo_svc 阶段表](sdpo_svc/w0/sdpo-svc-a-group-579948+589464+589465+592879-w0-s50-t93-c93/stages.tsv) |

LoRA `667309` 的 Code 重启作业 `667886` 和后续导出与评测记录 `668476` 也可在同一实验目录查看。该目录的阶段表列出实际采用的 Code20 作业 `668503`。[LoRA 阶段表](sdpo_lora/lr1e-5__w0__m93-50-93-20/sdpo-lora-617153+667309+668503-lr1e-5-w0-m93-s50-t93-c20/stages.tsv)
