# TMLR grid: round 50, mean ± std over seeds

RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.

| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |
|---|---|---|---|---|---|---|
| fedavg_mean_clean | 5 | 16.12 ± 0.79 | 0.93 ± 0.01 | 1.8 ± 1.5 | 10.1 ± 2.3 | 7.4 ± 1.0 |
| fedavg_mean_backdoor | 5 | 16.80 ± 0.56 | 0.91 ± 0.01 | 51.5 ± 13.5 | 70.3 ± 13.8 | 9.8 ± 1.5 |
| fedavg_krum_clean | 5 | 17.48 ± 0.63 | 0.90 ± 0.02 | 9.1 ± 3.6 | 17.1 ± 5.6 | 15.0 ± 4.5 |
| fedavg_krum_backdoor | 5 | 18.19 ± 0.45 | 0.87 ± 0.03 | 13.3 ± 7.7 | 24.1 ± 8.4 | 21.5 ± 6.3 |
| fedavg_clip_clean | 5 | 16.14 ± 0.69 | 0.93 ± 0.02 | 2.4 ± 1.8 | 11.3 ± 2.5 | 8.4 ± 1.3 |
| fedavg_clip_backdoor | 5 | 16.46 ± 0.54 | 0.93 ± 0.01 | 22.7 ± 8.8 | 42.5 ± 10.7 | 9.3 ± 1.6 |
| fedrep_mean_clean | 5 | 14.93 ± 0.43 | 0.92 ± 0.01 | 2.6 ± 1.2 | 9.8 ± 2.4 | 7.0 ± 1.3 |
| fedrep_mean_backdoor | 5 | 15.34 ± 0.38 | 0.93 ± 0.01 | 6.5 ± 4.8 | 18.1 ± 7.9 | 7.5 ± 2.6 |
| fedrep_krum_clean | 5 | 17.14 ± 1.59 | 0.90 ± 0.03 | 4.2 ± 3.0 | 11.1 ± 2.5 | 9.5 ± 2.2 |
| fedrep_krum_backdoor | 5 | 18.50 ± 1.83 | 0.88 ± 0.03 | 6.2 ± 3.1 | 12.7 ± 3.3 | 10.0 ± 2.7 |
| fedrep_clip_clean | 5 | 15.01 ± 0.48 | 0.92 ± 0.02 | 2.3 ± 1.7 | 10.4 ± 2.5 | 7.8 ± 0.9 |
| fedrep_clip_backdoor | 5 | 15.34 ± 0.55 | 0.93 ± 0.02 | 5.7 ± 3.4 | 18.4 ± 6.1 | 7.7 ± 2.3 |
| centralized | 5 | 15.21 ± 0.81 | 0.94 ± 0.01 | 4.0 ± 2.5 | 13.5 ± 2.4 | 10.4 ± 3.2 |
| local_only | 5 | 17.20 ± 0.45 | 0.88 ± 0.01 | 11.4 ± 2.7 | 18.7 ± 1.6 | 16.9 ± 0.6 |
