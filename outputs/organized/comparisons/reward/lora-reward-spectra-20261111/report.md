# Dense vs sequence JS: Math parameter-update spectrum

Both updates are measured against the same starting model. For each projection matrix,
the top/bottom halves are split by singular-value rank. Percentages use squared Frobenius
norm (sum of squared singular values), so head + tail = 100%. The active spectrum
splits the first 64 singular slots in each matrix into top 32 and bottom 32.

| Metric | Dense JS | Sequence JS |
|---|---:|---:|
| Full update norm | 1.04123 | 0.556769 |
| Top 10% energy | 100.0000% | 100.0000% |
| Top 64 singular slots energy | 100.0000% | 100.0000% |
| Top 50% energy | 100.0000% | 100.0000% |
| Bottom 50% energy | 0.0000% | 0.0000% |
| Bottom 50% absolute norm | 1.76341e-05 | 1.76341e-05 |
| Active top 32 energy (within top 64) | 86.9094% | 85.4181% |
| Active bottom 32 energy (within top 64) | 13.0906% | 14.5819% |
| Active bottom 32 absolute norm | 0.376726 | 0.212609 |

## By projection type

| Projection | Dense full tail 50% | Sequence full tail 50% | Dense active tail 32/64 | Sequence active tail 32/64 |
|---|---:|---:|---:|---:|
| q_proj | 0.0000% | 0.0000% | 9.4868% | 9.8787% |
| k_proj | 0.0000% | 0.0000% | 7.8546% | 8.3694% |
| v_proj | 0.0000% | 0.0000% | 4.3036% | 5.5561% |
| o_proj | 0.0000% | 0.0000% | 13.2936% | 15.9035% |
| gate_proj | 0.0000% | 0.0000% | 15.0700% | 16.7493% |
| up_proj | 0.0000% | 0.0000% | 12.7743% | 15.0981% |
| down_proj | 0.0000% | 0.0000% | 18.7145% | 21.5268% |

Relative tail energy and absolute tail norm answer different questions; compare both.
These are cumulative final weight changes, not individual optimizer steps or gradients.
