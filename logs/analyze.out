# E000032 results

Median over 10 seeds (new data draw per seed); extrapolation test inputs in [2, 8], training inputs in [0.5, 2].

| Task | Arm | interp nRMSE (median) | extrap nRMSE (median) | exact recovery (of 10) [95% CI] | diverged |
|---|---|---|---|---|---|
| prod3 | logmul_dense | 1.76e-03 | 6.58e-02 | 1 [0.00, 0.45] | 0 |
| prod3 | logmul_tern | 5.08e-07 | 9.26e-07 | 2 [0.03, 0.56] | 0 |
| prod3 | nmu | 2.93e-04 | 1.12e-04 | 1 [0.00, 0.45] | 0 |
| prod3 | mlp | 6.15e-03 | 1.37e+00 | n/a | 0 |
| ratio | logmul_dense | 2.18e-03 | 3.18e-02 | 1 [0.00, 0.45] | 0 |
| ratio | logmul_tern | 1.46e-07 | 2.39e-07 | 1 [0.00, 0.45] | 0 |
| ratio | nmu | 4.83e-01 | 1.06e+01 | 0 [0.00, 0.31] | 0 |
| ratio | mlp | 6.14e-03 | 3.49e-01 | n/a | 0 |
| ratio2 | logmul_dense | 8.82e-04 | 1.99e-02 | 1 [0.00, 0.45] | 0 |
| ratio2 | logmul_tern | 1.49e-07 | 1.61e-07 | 1 [0.00, 0.45] | 0 |
| ratio2 | nmu | 5.11e-01 | 2.81e+02 | 0 [0.00, 0.31] | 0 |
| ratio2 | mlp | 4.54e-03 | 2.98e-01 | n/a | 0 |
| sqratio | logmul_dense | 1.25e-03 | 2.24e-02 | 0 [0.00, 0.31] | 0 |
| sqratio | logmul_tern | 1.81e-01 | 7.70e-01 | 0 [0.00, 0.31] | 0 |
| sqratio | nmu | 4.23e-01 | 3.55e+00 | 0 [0.00, 0.31] | 0 |
| sqratio | mlp | 2.84e-03 | 3.53e-01 | n/a | 0 |

Confirmatory: extrapolation nRMSE ratio logmul_tern / logmul_dense (paired by seed; < 1 = ternary better), Holm over 3, TOST margin ±10%

| Task | ratio (95% CI) | p (raw) | p (Holm) | p (TOST) | verdict |
|---|---|---|---|---|---|
| prod3 | 8.5e-05 [5.68e-06, 0.00127] | 0.0000 | 0.0000 | 1.0000 | difference |
| ratio | 1.08e-05 [5.33e-06, 2.19e-05] | 0.0000 | 0.0000 | 1.0000 | difference |
| ratio2 | 9.86e-06 [4.53e-06, 2.15e-05] | 0.0000 | 0.0000 | 1.0000 | difference |

Readability criterion (logmul_tern recovers the exact formula in at least 8 of 10 seeds on every one of the 3 representable tasks): **not met** (prod3: 2/10, ratio: 1/10, ratio2: 1/10).

Exploratory ternarization gap on interpolation (median interp nRMSE ratio logmul_tern / logmul_dense):

| Task | ratio |
|---|---|
| prod3 | 0.000288 |
| ratio | 6.69e-05 |
| ratio2 | 0.000169 |
| sqratio | 145 |
