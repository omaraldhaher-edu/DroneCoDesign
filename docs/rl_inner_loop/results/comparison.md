Design-level comparison: the teammates' tuned cascaded controller vs the RL policy.

- **tuned rank**: the design's position when the tuned controller sorts all 20 designs by nominal lap time (1 = fastest). Used as the design's fixed ID throughout.
- **RL rank**: the same designs re-sorted by RL nominal lap time (only designs every RL seed completes).
- **design**: motor stator size and KV / propeller · battery capacity (all 6S) · frame size.
- **RL lap**: mean over seeds ± seed std. **RL seeds ok**: seeds whose nominal lap completed. **RL lap, some seeds only**: for designs not every seed completes, the mean over the seeds that did; these designs are unreliable and are excluded from the RL rank and the correlations. **held-out**: laps completed over the teammates' 40 held-out scenarios (summed over seeds for RL).

| tuned rank | RL rank | design | T/W | tuned lap [s] | RL lap [s] | RL lap, some seeds only [s] | RL seeds ok | RL held-out | tuned held-out |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 8 | 1 | 2207 1900KV / DAL5046 · 1050 mAh · 5in | 6.92 | 5.754 | 2.896 ± 0.071 | — | 2/2 | 80/80 | 33/40 |
| 7 | 2 | 2207 1900KV / DAL5046 · 1300 mAh · 5in | 6.74 | 5.754 | 2.898 ± 0.084 | — | 2/2 | 80/80 | 33/40 |
| 10 | 3 | 2207 1700KV / HQ5543 · 1050 mAh · 5in | 6.78 | 5.903 | 2.904 ± 0.070 | — | 2/2 | 80/80 | 34/40 |
| 12 | 4 | 2207 1900KV / DAL5046 · 1050 mAh · 6in | 6.62 | 6.053 | 2.908 ± 0.092 | — | 2/2 | 80/80 | 33/40 |
| 9 | 5 | 2207 1700KV / HQ5543 · 1300 mAh · 5in | 6.62 | 5.902 | 2.912 ± 0.078 | — | 2/2 | 80/80 | 34/40 |
| 14 | 6 | 2207 1700KV / HQ5543 · 1050 mAh · 6in | 6.50 | 6.064 | 2.926 ± 0.075 | — | 2/2 | 80/80 | 32/40 |
| 11 | 7 | 2207 1900KV / DAL5046 · 1300 mAh · 6in | 6.47 | 6.052 | 2.930 ± 0.088 | — | 2/2 | 80/80 | 33/40 |
| 13 | 8 | 2207 1700KV / HQ5543 · 1300 mAh · 6in | 6.34 | 6.063 | 2.947 ± 0.072 | — | 2/2 | 80/80 | 32/40 |
| 4 | 9 | 2207 1900KV / DAL5046 · 2200 mAh · 5in | 5.85 | 5.601 | 3.011 ± 0.065 | — | 2/2 | 80/80 | 36/40 |
| 6 | 10 | 2207 1700KV / HQ5543 · 2200 mAh · 5in | 5.73 | 5.750 | 3.033 ± 0.052 | — | 2/2 | 80/80 | 34/40 |
| 2 | 11 | 2207 1900KV / DAL5046 · 2200 mAh · 6in | 5.64 | 4.067 | 3.089 ± 0.049 | — | 2/2 | 80/80 | — |
| 1 | 12 | 2207 1700KV / HQ5543 · 2200 mAh · 6in | 5.53 | 4.066 | 3.134 ± 0.047 | — | 2/2 | 79/80 | 38/40 |
| 5 | 13 | 2207 1900KV / DAL5046 · 2200 mAh · 7in | 5.35 | 5.621 | 3.306 ± 0.033 | — | 2/2 | 35/80 | 28/40 |
| 18 | 14 | 2207 1700KV / HQ5543 · 2200 mAh · 7in | 5.24 | 6.889 | 3.383 ± 0.013 | — | 2/2 | 16/80 | — |
| 3 | — | 2207 1900KV / DAL5046 · 1050 mAh · 7in | 6.23 | 5.496 | — | 3.048 | 1/2 | 36/80 | — |
| 15 | — | 2207 1900KV / DAL5046 · 1300 mAh · 7in | 6.09 | 6.654 | — | 3.110 | 1/2 | 37/80 | 31/40 |
| 16 | — | 2207 1700KV / HQ5543 · 1050 mAh · 7in | 6.11 | 6.686 | — | 3.123 | 1/2 | 28/80 | — |
| 17 | — | 2207 1700KV / HQ5543 · 1300 mAh · 7in | 5.97 | 6.822 | — | 3.154 | 1/2 | 28/80 | — |
| 19 | — | 2807 1300KV / HQ743 · 2200 mAh · 7in | 6.58 | 7.949 | — | — | 0/2 | 0/80 | — |
| 20 | — | 2807 1300KV / HQ743 · 1300 mAh · 7in | 7.44 | 9.103 | — | — | 0/2 | 0/80 | — |

- Spearman ρ (tuned vs RL lap time over designs both complete): **-0.24**
- Spearman ρ (T/W vs lap time): tuned 0.304, RL -0.996
- Best tuned: 2207 1700KV / HQ5543 · 2200 mAh · 6in (tuned rank 1); best RL: 2207 1900KV / DAL5046 · 1050 mAh · 5in (tuned rank 8); within 2× noise floor of RL best (tuned ranks): [8, 7, 10, 12, 9, 14, 11, 13]
