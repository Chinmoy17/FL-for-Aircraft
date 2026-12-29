# TMLR grid: round 50, mean ± std over seeds

RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.

| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |
|---|---|---|---|---|---|---|
| fedavg_krum_backdoor | 5 | 18.36 ± 1.56 | 0.88 ± 0.03 | 30.9 ± 13.8 | 43.5 ± 14.6 | 16.5 ± 5.5 |
| fedrep_mean_backdoor | 5 | 15.78 ± 0.47 | 0.91 ± 0.01 | 17.3 ± 5.5 | 31.2 ± 6.2 | 7.2 ± 2.1 |
| fedrep_krum_backdoor | 5 | 16.62 ± 1.17 | 0.90 ± 0.01 | 14.6 ± 6.2 | 23.7 ± 6.4 | 6.1 ± 2.7 |
