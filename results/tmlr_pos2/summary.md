# TMLR grid: round 50, mean ± std over seeds

RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.

| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |
|---|---|---|---|---|---|---|
| fedavg_krum_backdoor | 5 | 18.95 ± 1.92 | 0.88 ± 0.02 | 14.4 ± 5.3 | 20.9 ± 10.0 | 16.9 ± 10.8 |
| fedrep_mean_backdoor | 5 | 15.93 ± 0.49 | 0.90 ± 0.01 | 19.3 ± 7.6 | 29.2 ± 7.7 | 6.8 ± 1.8 |
| fedrep_krum_backdoor | 5 | 18.35 ± 1.86 | 0.89 ± 0.04 | 5.7 ± 5.7 | 14.1 ± 8.2 | 10.5 ± 8.1 |
