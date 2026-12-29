# TMLR grid: round 50, mean ± std over seeds

RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.

| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |
|---|---|---|---|---|---|---|
| fedavg_nnm_clean | 5 | 17.50 ± 0.65 | 0.92 ± 0.02 | 6.3 ± 3.9 | 15.6 ± 3.4 | 12.6 ± 3.1 |
| fedavg_nnm_backdoor | 5 | 17.15 ± 0.58 | 0.90 ± 0.02 | 6.5 ± 3.1 | 16.6 ± 1.7 | 13.7 ± 1.7 |
| fedavg_geomed_clean | 5 | 17.16 ± 0.98 | 0.92 ± 0.01 | 3.3 ± 2.3 | 12.4 ± 3.8 | 9.5 ± 3.4 |
| fedavg_geomed_backdoor | 5 | 17.61 ± 0.26 | 0.90 ± 0.02 | 62.9 ± 16.0 | 76.2 ± 11.3 | 15.5 ± 4.6 |
| fedrep_nnm_clean | 5 | 16.25 ± 0.36 | 0.92 ± 0.01 | 1.9 ± 1.3 | 10.5 ± 3.8 | 7.8 ± 3.3 |
| fedrep_nnm_backdoor | 5 | 16.65 ± 0.37 | 0.92 ± 0.01 | 2.0 ± 1.4 | 11.9 ± 3.8 | 8.9 ± 3.0 |
| fedrep_geomed_clean | 5 | 15.62 ± 0.77 | 0.91 ± 0.02 | 2.5 ± 2.9 | 8.1 ± 3.4 | 6.0 ± 3.4 |
| fedrep_geomed_backdoor | 5 | 15.91 ± 0.24 | 0.92 ± 0.02 | 22.5 ± 8.8 | 39.5 ± 11.2 | 7.2 ± 3.4 |
