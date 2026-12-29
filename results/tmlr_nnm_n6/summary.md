# TMLR grid: round 50, mean ± std over seeds

RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.

| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |
|---|---|---|---|---|---|---|
| fedavg_nnm_clean | 5 | 16.56 ± 0.46 | 0.92 ± 0.02 | 3.0 ± 2.2 | 14.3 ± 1.8 | 11.6 ± 0.8 |
| fedavg_nnm_backdoor | 5 | 16.46 ± 0.32 | 0.92 ± 0.02 | 5.7 ± 3.1 | 16.3 ± 2.6 | 12.2 ± 3.2 |
| fedrep_nnm_clean | 5 | 15.32 ± 0.39 | 0.91 ± 0.01 | 2.2 ± 0.8 | 10.7 ± 2.4 | 8.3 ± 1.9 |
| fedrep_nnm_backdoor | 5 | 15.57 ± 0.62 | 0.92 ± 0.01 | 4.1 ± 2.1 | 14.4 ± 4.3 | 8.1 ± 2.7 |
