# Case benchmark results (test split)

Mean ± 95 % t-interval over seeds. 539 positive and 53,900 negative test cases (base rate 0.0099). Budget: the top 1 % of ranked cases.

| method | seeds | AUPRC | F1 | precision @1% | recall @1% | recall (F1 threshold) | ECE (recalibrated) |
|---|---|---|---|---|---|---|---|
| Gradient boosting: cross-branch spread only | 5 | 0.225 ± 0.005 | 0.404 ± 0.004 | 0.383 ± 0.002 | 0.388 ± 0.002 | 0.380 ± 0.002 | 0.007 ± 0.000 |
| Gradient boosting: case shape only | 5 | 0.640 ± 0.006 | 0.647 ± 0.005 | 0.607 ± 0.008 | 0.613 ± 0.008 | 0.541 ± 0.023 | 0.002 ± 0.000 |
| Gradient boosting: case summaries (pooled data) | 5 | 0.803 ± 0.010 | 0.757 ± 0.013 | 0.719 ± 0.006 | 0.727 ± 0.007 | 0.667 ± 0.018 | 0.001 ± 0.000 |
| Transformer: local only (3 separate models) | 5 | 0.798 ± 0.011 | 0.738 ± 0.016 | 0.723 ± 0.015 | 0.731 ± 0.015 | 0.658 ± 0.014 | 0.001 ± 0.000 |
| Transformer: federated, FedAvg | 5 | 0.803 ± 0.006 | 0.750 ± 0.012 | 0.720 ± 0.006 | 0.728 ± 0.006 | 0.639 ± 0.026 | 0.001 ± 0.000 |
| Transformer: federated, FedProx | 5 | 0.794 ± 0.014 | 0.741 ± 0.010 | 0.719 ± 0.019 | 0.727 ± 0.019 | 0.633 ± 0.034 | 0.001 ± 0.000 |
| Transformer: pooled data, split cases | 5 | 0.827 ± 0.006 | 0.754 ± 0.011 | 0.745 ± 0.008 | 0.753 ± 0.008 | 0.708 ± 0.034 | 0.001 ± 0.000 |
| Transformer: centralized, full cases | 5 | 0.841 ± 0.013 | 0.778 ± 0.012 | 0.763 ± 0.016 | 0.771 ± 0.016 | 0.705 ± 0.026 | 0.001 ± 0.000 |

## Other budgets, structuring-like schemes, calibration

| method | seeds | recall @0.5% | recall @2% | recall @1%, structuring-like | ECE (raw) | false-positive rate |
|---|---|---|---|---|---|---|
| Gradient boosting: cross-branch spread only | 5 | 0.249 ± 0.009 | 0.423 ± 0.004 | 0.399 ± 0.002 | 0.009 ± 0.000 | 0.005 ± 0.000 |
| Gradient boosting: case shape only | 5 | 0.450 ± 0.010 | 0.672 ± 0.005 | 0.581 ± 0.011 | 0.001 ± 0.000 | 0.001 ± 0.000 |
| Gradient boosting: case summaries (pooled data) | 5 | 0.502 ± 0.004 | 0.836 ± 0.013 | 0.717 ± 0.017 | 0.001 ± 0.000 | 0.001 ± 0.000 |
| Transformer: local only (3 separate models) | 5 | 0.485 ± 0.014 | 0.848 ± 0.015 | 0.731 ± 0.018 | 0.007 ± 0.003 | 0.001 ± 0.000 |
| Transformer: federated, FedAvg | 5 | 0.503 ± 0.003 | 0.837 ± 0.007 | 0.732 ± 0.009 | 0.011 ± 0.002 | 0.001 ± 0.000 |
| Transformer: federated, FedProx | 5 | 0.498 ± 0.009 | 0.824 ± 0.036 | 0.727 ± 0.020 | 0.013 ± 0.006 | 0.001 ± 0.000 |
| Transformer: pooled data, split cases | 5 | 0.491 ± 0.005 | 0.877 ± 0.006 | 0.753 ± 0.009 | 0.006 ± 0.002 | 0.002 ± 0.001 |
| Transformer: centralized, full cases | 5 | 0.503 ± 0.004 | 0.875 ± 0.013 | 0.773 ± 0.024 | 0.004 ± 0.002 | 0.001 ± 0.000 |

## Each branch judged on its own part of the cases (AUPRC)

| method | seeds | US-domestic | Europe | RestOfWorld |
|---|---|---|---|---|
| Transformer: local only (3 separate models) | 5 | 0.848 ± 0.007 | 0.862 ± 0.007 | 0.773 ± 0.015 |
| Transformer: federated, FedAvg | 5 | 0.838 ± 0.010 | 0.865 ± 0.007 | 0.811 ± 0.010 |
| Transformer: federated, FedProx | 5 | 0.831 ± 0.020 | 0.863 ± 0.008 | 0.818 ± 0.011 |
| Transformer: pooled data, split cases | 5 | 0.845 ± 0.016 | 0.875 ± 0.006 | 0.811 ± 0.011 |

## Recall at the 1 % budget by scheme type (mean over seeds)

| method | BIPARTITE | CYCLE | FAN-IN | FAN-OUT | GATHER-SCATTER | RANDOM | SCATTER-GATHER | STACK |
|---|---|---|---|---|---|---|---|---|
| Gradient boosting: cross-branch spread only | 0.42 | 0.32 | 0.41 | 0.37 | 0.43 | 0.30 | 0.38 | 0.49 |
| Gradient boosting: case shape only | 0.62 | 0.82 | 0.54 | 0.50 | 0.60 | 0.45 | 0.70 | 0.79 |
| Gradient boosting: case summaries (pooled data) | 0.65 | 0.90 | 0.70 | 0.57 | 0.86 | 0.58 | 0.77 | 0.88 |
| Transformer: local only (3 separate models) | 0.72 | 0.83 | 0.70 | 0.62 | 0.85 | 0.58 | 0.79 | 0.85 |
| Transformer: federated, FedAvg | 0.65 | 0.81 | 0.69 | 0.59 | 0.90 | 0.61 | 0.79 | 0.87 |
| Transformer: federated, FedProx | 0.65 | 0.83 | 0.69 | 0.56 | 0.91 | 0.60 | 0.79 | 0.87 |
| Transformer: pooled data, split cases | 0.70 | 0.85 | 0.71 | 0.66 | 0.90 | 0.62 | 0.78 | 0.88 |
| Transformer: centralized, full cases | 0.73 | 0.88 | 0.74 | 0.65 | 0.93 | 0.63 | 0.80 | 0.88 |

## Latency per case (ms, one case at a time)

| method | p50 | p95 | device |
|---|---|---|---|
| Transformer: local only (3 separate models) | 1.3 | 2.5 | cuda |
| Transformer: federated, FedAvg | 1.3 | 2.5 | cuda |
| Transformer: federated, FedProx | 1.2 | 2.5 | cuda |
| Transformer: pooled data, split cases | 1.3 | 2.5 | cuda |
| Transformer: centralized, full cases | 1.3 | 1.3 | cuda |
