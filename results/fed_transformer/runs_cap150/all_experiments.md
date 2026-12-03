# All experiments (test split, mean ± 95 % interval over seeds)

`fed_transformer` is the main run. Baseline gradient-boosting rows are in `fed_transformer/results.md`.

| experiment | setting | seeds | validation AUPRC | test AUPRC | recall @1% | F1 |
|---|---|---|---|---|---|---|
| fed_transformer | centralized | 5 | 0.900 | 0.841 ± 0.013 | 0.771 ± 0.016 | 0.778 ± 0.012 |
| fed_transformer | centralized_fragments | 5 | 0.882 | 0.827 ± 0.006 | 0.753 ± 0.008 | 0.754 ± 0.011 |
| fed_transformer | fedavg | 5 | 0.877 | 0.805 ± 0.006 | 0.731 ± 0.013 | 0.752 ± 0.006 |
| fed_transformer | fedprox | 5 | 0.864 | 0.797 ± 0.016 | 0.725 ± 0.014 | 0.745 ± 0.018 |
| fed_transformer | local | 5 | 0.869 | 0.798 ± 0.011 | 0.731 ± 0.015 | 0.738 ± 0.016 |
| graph_model | centralized | 5 | 0.916 | 0.858 ± 0.005 | 0.788 ± 0.006 | 0.796 ± 0.015 |
| graph_model | fedavg | 5 | 0.880 | 0.818 ± 0.013 | 0.742 ± 0.008 | 0.765 ± 0.008 |
| graph_model | fedprox | 5 | 0.880 | 0.820 ± 0.019 | 0.745 ± 0.013 | 0.760 ± 0.013 |
| graph_model | local | 5 | 0.894 | 0.822 ± 0.004 | 0.755 ± 0.012 | 0.760 ± 0.006 |
| without_accounts | centralized | 5 | 0.843 | 0.754 ± 0.018 | 0.694 ± 0.030 | 0.691 ± 0.024 |
| without_accounts | fedavg | 5 | 0.790 | 0.655 ± 0.033 | 0.579 ± 0.038 | 0.603 ± 0.022 |
| without_accounts | local | 5 | 0.787 | 0.694 ± 0.021 | 0.640 ± 0.021 | 0.644 ± 0.023 |
| without_amounts | centralized | 5 | 0.815 | 0.744 ± 0.013 | 0.688 ± 0.011 | 0.751 ± 0.012 |
| without_amounts | fedavg | 5 | 0.762 | 0.709 ± 0.014 | 0.672 ± 0.018 | 0.728 ± 0.015 |
| without_amounts | local | 5 | 0.760 | 0.690 ± 0.015 | 0.653 ± 0.006 | 0.704 ± 0.012 |
| without_branches | centralized | 5 | 0.889 | 0.837 ± 0.009 | 0.760 ± 0.015 | 0.777 ± 0.007 |
| without_branches | fedavg | 5 | 0.843 | 0.776 ± 0.014 | 0.702 ± 0.011 | 0.720 ± 0.020 |
| without_branches | local | 5 | 0.865 | 0.808 ± 0.005 | 0.732 ± 0.014 | 0.752 ± 0.013 |
| without_time | centralized | 5 | 0.895 | 0.843 ± 0.009 | 0.766 ± 0.010 | 0.774 ± 0.008 |
| without_time | fedavg | 5 | 0.865 | 0.786 ± 0.009 | 0.718 ± 0.012 | 0.735 ± 0.015 |
| without_time | local | 5 | 0.856 | 0.788 ± 0.018 | 0.727 ± 0.024 | 0.729 ± 0.017 |
