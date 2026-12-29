# TMLR grid: round 50, mean ± std over seeds

RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.

| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |
|---|---|---|---|---|---|---|
| fedavg_krum_backdoor | 5 | 17.31 ± 1.33 | 0.89 ± 0.04 | 11.7 ± 7.8 | 24.3 ± 12.5 | 20.5 ± 11.6 |
| fedrep_mean_backdoor | 5 | 15.60 ± 0.30 | 0.90 ± 0.02 | 46.4 ± 11.8 | 64.6 ± 13.1 | 8.1 ± 1.2 |
| fedrep_krum_backdoor | 5 | 19.00 ± 1.26 | 0.88 ± 0.01 | 3.7 ± 3.4 | 13.0 ± 5.2 | 9.8 ± 4.0 |
