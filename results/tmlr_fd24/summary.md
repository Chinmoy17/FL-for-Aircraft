# TMLR grid: round 50, mean ± std over seeds

RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.

| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |
|---|---|---|---|---|---|---|
| fedavg_mean_clean | 5 | 20.52 ± 0.56 | 0.85 ± 0.01 | 11.5 ± 2.5 | 29.4 ± 3.6 | 21.4 ± 1.6 |
| fedavg_mean_backdoor | 5 | 19.90 ± 0.48 | 0.86 ± 0.01 | 100.0 ± 0.0 | 100.0 ± 0.0 | 21.0 ± 2.5 |
| fedavg_krum_clean | 5 | 23.47 ± 1.47 | 0.80 ± 0.03 | 16.2 ± 4.6 | 32.4 ± 5.6 | 24.5 ± 5.8 |
| fedavg_krum_backdoor | 5 | 26.82 ± 1.69 | 0.75 ± 0.03 | 25.8 ± 9.3 | 44.2 ± 11.3 | 31.1 ± 16.3 |
| fedavg_clip_clean | 5 | 20.65 ± 0.41 | 0.84 ± 0.01 | 10.8 ± 2.8 | 28.4 ± 3.7 | 21.1 ± 1.1 |
| fedavg_clip_backdoor | 5 | 19.86 ± 0.19 | 0.85 ± 0.02 | 100.0 ± 0.0 | 100.0 ± 0.0 | 21.1 ± 1.0 |
| fedrep_mean_clean | 5 | 19.99 ± 0.72 | 0.84 ± 0.01 | 9.1 ± 1.5 | 26.8 ± 1.0 | 15.8 ± 1.7 |
| fedrep_mean_backdoor | 5 | 19.19 ± 1.01 | 0.85 ± 0.02 | 99.8 ± 0.5 | 100.0 ± 0.1 | 13.4 ± 2.5 |
| fedrep_krum_clean | 5 | 22.90 ± 1.81 | 0.81 ± 0.03 | 18.7 ± 5.2 | 38.8 ± 5.7 | 26.6 ± 4.1 |
| fedrep_krum_backdoor | 5 | 27.79 ± 0.79 | 0.73 ± 0.02 | 18.6 ± 2.2 | 36.0 ± 2.9 | 25.9 ± 2.7 |
| fedrep_clip_clean | 5 | 20.05 ± 0.62 | 0.83 ± 0.02 | 8.5 ± 2.5 | 26.8 ± 2.6 | 16.0 ± 1.8 |
| fedrep_clip_backdoor | 5 | 19.69 ± 0.68 | 0.84 ± 0.01 | 97.9 ± 2.1 | 99.4 ± 0.6 | 16.0 ± 3.1 |
| centralized | 5 | 18.14 ± 0.38 | 0.88 ± 0.02 | 11.1 ± 2.2 | 29.7 ± 3.9 | 17.7 ± 2.2 |
| local_only | 5 | 23.15 ± 0.40 | 0.82 ± 0.01 | 19.1 ± 4.5 | 41.1 ± 3.9 | 30.7 ± 1.1 |
