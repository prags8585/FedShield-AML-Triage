# GIN on AML Medium HI, 100 epochs

Published (Egressy et al. 2024, Table 2, GIN, AML Medium HI): minority-class test F1 **42.2 ± 0.44 %** (5 seeds, 100 epochs).

## Per seed, epoch chosen on validation F1 (the official rule)

| seed | epochs | selected epoch | validation F1 % | **test F1 %** | highest-validation rule: epoch / test F1 % |
|---|---|---|---|---|---|
| 1 | 100 | 100 | 45.33 | **42.79** | 100 / 42.79 |
| 2 | 100 | 94 | 46.70 | **46.77** | 94 / 46.77 |
| 3 | 100 | 69 | 45.12 | **48.97** | 69 / 48.97 |
| 4 | 100 | 71 | 46.91 | **48.85** | 71 / 48.85 |
| 5 | 100 | 58 | 44.53 | **41.15** | 58 / 41.15 |

**5 seeds: mean 45.71 %, sample standard deviation 3.57** (population 3.19). Gap to the published mean: +3.51 points; inside the published range (41.76 to 42.64): no.

## How stable is the number? Last 20 epochs

| seed | mean test F1 % | spread between epochs (std) | mean validation F1 % |
|---|---|---|---|
| 1 | 38.50 | 3.59 | 41.20 |
| 2 | 40.31 | 3.65 | 43.09 |
| 3 | 39.35 | 5.54 | 40.89 |
| 4 | 40.40 | 4.98 | 40.36 |
| 5 | 34.67 | 4.15 | 37.66 |

Mean over seeds of the late-training test F1: **38.64 %**. The epoch-chosen numbers above are the best of 100 noisy validation values, so they are optimistic; this late-training average is the more typical level.

## Cost

| seed | median minutes per epoch | total hours |
|---|---|---|
| 1 | 21.8 | 36.4 |
| 2 | 22.1 | 36.8 |
| 3 | 22.2 | 36.9 |
| 4 | 21.9 | 36.7 |
| 5 | 22.2 | 36.9 |
