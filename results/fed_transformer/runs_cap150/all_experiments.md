# All experiments (test split, mean ± 95 % interval over seeds)

`fed_transformer` is the main run. Baseline gradient-boosting rows are in `fed_transformer/results.md`.

| experiment | setting | seeds | validation AUPRC | test AUPRC | recall @1% | F1 |
|---|---|---|---|---|---|---|
| fed_transformer | centralized | 5 | 0.900 | 0.841 ± 0.013 | 0.771 ± 0.016 | 0.778 ± 0.012 |
| fed_transformer | centralized_fragments | 5 | 0.882 | 0.827 ± 0.006 | 0.753 ± 0.008 | 0.754 ± 0.011 |
| fed_transformer | fedavg | 5 | 0.877 | 0.805 ± 0.006 | 0.731 ± 0.013 | 0.752 ± 0.006 |
| fed_transformer | fedprox | 5 | 0.864 | 0.797 ± 0.016 | 0.725 ± 0.014 | 0.745 ± 0.018 |
| fed_transformer | local | 5 | 0.869 | 0.798 ± 0.011 | 0.731 ± 0.015 | 0.738 ± 0.016 |
| fedprox_mu_0.001 | fedprox | 5 | 0.873 | 0.799 ± 0.024 | 0.720 ± 0.020 | 0.747 ± 0.015 |
| fedprox_mu_0.1 | fedprox | 5 | 0.850 | 0.781 ± 0.039 | 0.708 ± 0.041 | 0.735 ± 0.036 |
| fedprox_mu_1.0 | fedprox | 5 | 0.784 | 0.703 ± 0.033 | 0.648 ± 0.035 | 0.664 ± 0.024 |
| graph_model | centralized | 5 | 0.916 | 0.858 ± 0.005 | 0.788 ± 0.006 | 0.796 ± 0.015 |
| graph_model | fedavg | 5 | 0.880 | 0.818 ± 0.013 | 0.742 ± 0.008 | 0.765 ± 0.008 |
| graph_model | fedprox | 5 | 0.880 | 0.820 ± 0.019 | 0.745 ± 0.013 | 0.760 ± 0.013 |
| graph_model | local | 5 | 0.894 | 0.822 ± 0.004 | 0.755 ± 0.012 | 0.760 ± 0.006 |
| local_epochs_3 | fedavg | 5 | 0.876 | 0.809 ± 0.009 | 0.735 ± 0.009 | 0.755 ± 0.009 |
| local_epochs_5 | fedavg | 5 | 0.876 | 0.801 ± 0.015 | 0.728 ± 0.011 | 0.749 ± 0.010 |
| skew_label | fedavg | 5 | 0.852 | 0.756 ± 0.027 | 0.683 ± 0.030 | 0.716 ± 0.022 |
| skew_label | fedprox | 5 | 0.859 | 0.785 ± 0.019 | 0.711 ± 0.024 | 0.735 ± 0.016 |
| skew_label | local | 5 | 0.834 | 0.679 ± 0.027 | 0.616 ± 0.029 | 0.657 ± 0.026 |
| skew_type | fedavg | 5 | 0.835 | 0.716 ± 0.038 | 0.650 ± 0.021 | 0.705 ± 0.021 |
| skew_type | fedprox | 5 | 0.839 | 0.745 ± 0.013 | 0.674 ± 0.006 | 0.722 ± 0.008 |
| skew_type | local | 5 | 0.804 | 0.690 ± 0.012 | 0.627 ± 0.021 | 0.677 ± 0.007 |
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
