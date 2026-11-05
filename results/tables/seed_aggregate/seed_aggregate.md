# Multi-seed aggregate (mean ± sample std over seeds)

### setup2

| horizon | n_seeds | accuracy | f1_macro | balanced_accuracy | cross_entropy_loss |
|---|---|---|---|---|---|
| 10 | 4 | 0.8260 ± 0.0026 | 0.7068 ± 0.0050 | 0.6653 ± 0.0048 | 0.4774 ± 0.0090 |
| 20 | 4 | 0.7277 ± 0.0029 | 0.6227 ± 0.0022 | 0.5986 ± 0.0007 | 0.6806 ± 0.0062 |
| 50 | 4 | 0.7772 ± 0.0054 | 0.7596 ± 0.0053 | 0.7568 ± 0.0039 | 0.5831 ± 0.0158 |

### q2

| kind | n_seeds | accuracy | balanced_accuracy | macro_f1 | nll |
|---|---|---|---|---|---|
| cross_stock | 4 | 0.3784 ± 0.0099 | 0.3629 ± 0.0028 | 0.2382 ± 0.0064 | 1.6538 ± 0.0759 |
| same_stock | 4 | 0.5934 ± 0.0189 | 0.5543 ± 0.0128 | 0.5470 ± 0.0205 | 0.8953 ± 0.0180 |

### lobster

| experiment | input_scaling | label_protocol | horizon | model | n_seeds | accuracy_mean | macro_f1_mean | mcc_mean | balanced_accuracy_mean |
|---|---|---|---|---|---|---|---|---|---|
| frozen_encoder_mlp_probe | source_marginal_matched | forward | 10 | frozen_DeepLOB_plus_MLP_head | 3 | 0.5190 ± 0.0803 | 0.3082 ± 0.0289 | 0.0293 ± 0.0248 | 0.3633 ± 0.0194 |
| frozen_encoder_mlp_probe | source_marginal_matched | forward | 10 | last_move_baseline | 3 | 0.6200 ± 0.0000 | 0.3778 ± 0.0000 | 0.0670 ± 0.0000 | 0.3777 ± 0.0000 |
| frozen_encoder_mlp_probe | source_marginal_matched | forward | 20 | frozen_DeepLOB_plus_MLP_head | 3 | 0.5495 ± 0.0494 | 0.3130 ± 0.0401 | 0.0412 ± 0.0180 | 0.3581 ± 0.0053 |
| frozen_encoder_mlp_probe | source_marginal_matched | forward | 20 | last_move_baseline | 3 | 0.5948 ± 0.0000 | 0.3699 ± 0.0000 | 0.0720 ± 0.0000 | 0.3774 ± 0.0000 |
| frozen_encoder_mlp_probe | source_marginal_matched | forward | 50 | frozen_DeepLOB_plus_MLP_head | 3 | 0.6064 ± 0.0017 | 0.3576 ± 0.0090 | 0.0703 ± 0.0126 | 0.3656 ± 0.0085 |
| frozen_encoder_mlp_probe | source_marginal_matched | forward | 50 | last_move_baseline | 3 | 0.5479 ± 0.0000 | 0.3403 ± 0.0000 | 0.0785 ± 0.0000 | 0.3784 ± 0.0000 |
| zero_shot | raw_unadjusted | forward | 10 | DeepLOB_zero_shot | 3 | 0.6289 ± 0.0076 | 0.2768 ± 0.0505 | 0.0066 ± 0.0088 | 0.3367 ± 0.0057 |
| zero_shot | raw_unadjusted | forward | 10 | last_move_baseline | 3 | 0.6200 ± 0.0000 | 0.3778 ± 0.0000 | 0.0670 ± 0.0000 | 0.3777 ± 0.0000 |
| zero_shot | raw_unadjusted | forward | 20 | DeepLOB_zero_shot | 3 | 0.4149 ± 0.1828 | 0.2232 ± 0.0335 | 0.0043 ± 0.0068 | 0.3387 ± 0.0051 |
| zero_shot | raw_unadjusted | forward | 20 | last_move_baseline | 3 | 0.5948 ± 0.0000 | 0.3699 ± 0.0000 | 0.0720 ± 0.0000 | 0.3774 ± 0.0000 |
| zero_shot | raw_unadjusted | forward | 50 | DeepLOB_zero_shot | 3 | 0.4439 ± 0.0536 | 0.2282 ± 0.0509 | 0.0150 ± 0.0074 | 0.3379 ± 0.0054 |
| zero_shot | raw_unadjusted | forward | 50 | last_move_baseline | 3 | 0.5479 ± 0.0000 | 0.3403 ± 0.0000 | 0.0785 ± 0.0000 | 0.3784 ± 0.0000 |
| zero_shot | raw_unadjusted | past_diagnostic | 10 | DeepLOB_zero_shot | 3 | 0.6485 ± 0.0262 | 0.2974 ± 0.0866 | 0.0421 ± 0.0742 | 0.3561 ± 0.0395 |
| zero_shot | raw_unadjusted | past_diagnostic | 20 | DeepLOB_zero_shot | 3 | 0.4397 ± 0.1624 | 0.2564 ± 0.0527 | 0.0720 ± 0.0616 | 0.3860 ± 0.0565 |
| zero_shot | raw_unadjusted | past_diagnostic | 50 | DeepLOB_zero_shot | 3 | 0.4598 ± 0.0678 | 0.2505 ± 0.0592 | 0.0755 ± 0.0046 | 0.3639 ± 0.0211 |
| zero_shot | source_marginal_matched | forward | 10 | DeepLOB_zero_shot | 3 | 0.6040 ± 0.0107 | 0.3103 ± 0.0335 | 0.0131 ± 0.0118 | 0.3412 ± 0.0046 |
| zero_shot | source_marginal_matched | forward | 10 | last_move_baseline | 3 | 0.6200 ± 0.0000 | 0.3778 ± 0.0000 | 0.0670 ± 0.0000 | 0.3777 ± 0.0000 |
| zero_shot | source_marginal_matched | forward | 20 | DeepLOB_zero_shot | 3 | 0.5460 ± 0.0321 | 0.2961 ± 0.0528 | 0.0182 ± 0.0069 | 0.3422 ± 0.0042 |
| zero_shot | source_marginal_matched | forward | 20 | last_move_baseline | 3 | 0.5948 ± 0.0000 | 0.3699 ± 0.0000 | 0.0720 ± 0.0000 | 0.3774 ± 0.0000 |
| zero_shot | source_marginal_matched | forward | 50 | DeepLOB_zero_shot | 3 | 0.5328 ± 0.0575 | 0.3493 ± 0.0314 | 0.0686 ± 0.0259 | 0.3695 ± 0.0131 |
| zero_shot | source_marginal_matched | forward | 50 | last_move_baseline | 3 | 0.5479 ± 0.0000 | 0.3403 ± 0.0000 | 0.0785 ± 0.0000 | 0.3784 ± 0.0000 |
| zero_shot | source_marginal_matched | past_diagnostic | 10 | DeepLOB_zero_shot | 3 | 0.6993 ± 0.0435 | 0.5822 ± 0.1189 | 0.4393 ± 0.1404 | 0.6349 ± 0.1083 |
| zero_shot | source_marginal_matched | past_diagnostic | 20 | DeepLOB_zero_shot | 3 | 0.6020 ± 0.0558 | 0.4876 ± 0.1287 | 0.3220 ± 0.1092 | 0.5094 ± 0.0961 |
| zero_shot | source_marginal_matched | past_diagnostic | 50 | DeepLOB_zero_shot | 3 | 0.6768 ± 0.0615 | 0.6161 ± 0.0349 | 0.4788 ± 0.0311 | 0.6374 ± 0.0119 |

### q

| q | q_interpretation | n_seeds | test_accuracy | test_macro_f1 | test_mcc |
|---|---|---|---|---|---|
| 0 | all_future | 4 | 0.4425 ± 0.0146 | 0.4415 ± 0.0152 | 0.1656 ± 0.0195 |
| 5 | half_past_half_future | 4 | 0.6149 ± 0.0042 | 0.6119 ± 0.0043 | 0.4264 ± 0.0064 |
| 10 | all_past | 4 | 0.7891 ± 0.0018 | 0.7900 ± 0.0018 | 0.6839 ± 0.0028 |

### q_rel

| q | q_interpretation | n_seeds | test_accuracy | test_macro_f1 | test_mcc |
|---|---|---|---|---|---|
| 0 | all_future | 4 | 0.3892 ± 0.0084 | 0.3885 ± 0.0096 | 0.0880 ± 0.0088 |
| 5 | half_past_half_future | 4 | 0.3943 ± 0.0109 | 0.3890 ± 0.0108 | 0.0935 ± 0.0167 |
| 10 | all_past | 4 | 0.4214 ± 0.0105 | 0.4193 ± 0.0102 | 0.1356 ± 0.0167 |

### k

| k | h | n_seeds | test_accuracy | test_macro_f1 | test_mcc |
|---|---|---|---|---|---|
| 5 | 50 | 4 | 0.4132 ± 0.0105 | 0.3549 ± 0.0057 | 0.0456 ± 0.0094 |
| 10 | 50 | 4 | 0.3595 ± 0.0097 | 0.3560 ± 0.0076 | 0.0435 ± 0.0166 |
| 20 | 50 | 4 | 0.3736 ± 0.0211 | 0.3494 ± 0.0096 | 0.0256 ± 0.0082 |
| 50 | 50 | 4 | 0.4771 ± 0.0053 | 0.3516 ± 0.0090 | 0.0234 ± 0.0115 |

### rel

| horizon_events | n_seeds | test_accuracy | test_macro_f1 | test_mcc |
|---|---|---|---|---|
| 10 | 4 | 0.7906 ± 0.0044 | 0.7083 ± 0.0054 | 0.5807 ± 0.0076 |
| 20 | 4 | 0.6950 ± 0.0050 | 0.6273 ± 0.0037 | 0.4582 ± 0.0055 |
| 50 | 4 | 0.7613 ± 0.0052 | 0.7454 ± 0.0049 | 0.6290 ± 0.0073 |
| 100 | 4 | 0.7547 ± 0.0061 | 0.7550 ± 0.0062 | 0.6324 ± 0.0091 |

### cb

| condition | n_seeds | macro_f1 | mcc | balanced_accuracy | accuracy |
|---|---|---|---|---|---|
| balanced | 4 | 0.7839 ± 0.0109 | 0.6748 ± 0.0160 | 0.7855 ± 0.0104 | 0.7830 ± 0.0107 |
| flat_dominant | 4 | 0.6991 ± 0.0170 | 0.5680 ± 0.0211 | 0.7105 ± 0.0153 | 0.7038 ± 0.0157 |
| flat_rare | 4 | 0.7934 ± 0.0050 | 0.6879 ± 0.0078 | 0.7896 ± 0.0056 | 0.7908 ± 0.0056 |
| moderate | 4 | 0.7954 ± 0.0026 | 0.6907 ± 0.0037 | 0.7952 ± 0.0027 | 0.7938 ± 0.0025 |

