# Dense vs sequence JS: Math parameter-update spectrum

Both updates are measured against the same starting model. For each projection matrix,
the top/bottom halves are split by singular-value rank. Percentages use squared Frobenius
norm (sum of squared singular values), so head + tail = 100%. The active spectrum
splits the first 64 singular slots in each matrix into top 32 and bottom 32.

| Metric | Dense JS | Sequence JS |
|---|---:|---:|
| Full update norm | 4.60461 | 4.0621 |
| Top 10% energy | 57.3969% | 59.2889% |
| Top 64 singular slots energy | 35.9099% | 39.7852% |
| Top 50% energy | 89.5602% | 89.3207% |
| Bottom 50% energy | 10.4398% | 10.6793% |
| Bottom 50% absolute norm | 1.48778 | 1.32746 |
| Active top 32 energy (within top 64) | 75.8468% | 78.4598% |
| Active bottom 32 energy (within top 64) | 24.1532% | 21.5402% |
| Active bottom 32 absolute norm | 1.35609 | 1.18915 |

## By projection type

| Projection | Dense full tail 50% | Sequence full tail 50% | Dense active tail 32/64 | Sequence active tail 32/64 |
|---|---:|---:|---:|---:|
| q_proj | 5.5209% | 6.2018% | 23.4535% | 20.4462% |
| k_proj | 8.4558% | 9.0957% | 24.1928% | 21.7923% |
| v_proj | 10.3333% | 10.1393% | 24.4078% | 21.1716% |
| o_proj | 6.0566% | 6.0024% | 22.6250% | 19.3891% |
| gate_proj | 12.3763% | 12.9466% | 25.1185% | 22.8998% |
| up_proj | 11.2040% | 11.5544% | 24.3462% | 21.8974% |
| down_proj | 12.3500% | 12.0971% | 24.1882% | 22.0656% |

Relative tail energy and absolute tail norm answer different questions; compare both.
These are cumulative final weight changes, not individual optimizer steps or gradients.
