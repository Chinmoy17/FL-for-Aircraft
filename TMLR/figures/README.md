# TMLR figures

Editable `.drawio` sources with PDF (for LaTeX) and PNG exports, built by
[make_figures.py](make_figures.py). Sensor curves come straight from `Dataset/`, and the
numbers in Figure 1(c) from `results/tmlr/summary.csv`.

| File | What it shows | In the paper |
|---|---|---|
| `fig1_overview` | Honest heterogeneity (real P30 data), the federation with one compromised operator, and the results grid | Figure 1 |
| `fig2_heterogeneity` | P30, BPR and T30 per engine, FD001 vs FD003, and where the T30 trigger sits | Figure 2 |
| `fig3_architecture` | The model as coded, the shared/private split and one FedRep round | Figure 3 |
| `fig4_threat` | The failure-masking backdoor from poisoning to inference | Figure 4 |
| `fig5_results` (matplotlib, [../make_results.py](../make_results.py)) | ASR by round, and ASR vs RMSE | Figure 5 |

**Claims these figures make (checked against the code and data)**

- In FD003, P30, BPR, W31, W32 and phi trend upward or downward in two groups that match
  engine for engine (56 behave like FD001, 44 the opposite way). C-MAPSS does not label
  fault mode per engine, so describe this as *consistent with* the two fault modes.
- The model has no pooling between convolutions, uses GroupNorm with 8 groups and dropout
  0.2 after the trunk.
- The attacker's mean weight is its share of training windows (about 30% at seed 42).

The `draw/` folder holds first-round figures with old, unverified numbers; do not use them.

**Rebuild** (from the repo root):

```powershell
python TMLR\make_results.py                          # tables + Figure 5 (needs matplotlib)
.venv\Scripts\python.exe TMLR\figures\make_figures.py  # Figures 1-4, exported by draw.io Desktop
& "$env:LOCALAPPDATA\Programs\research-tools\build-paper.ps1" TMLR\main.tex -Previews
```

Icons: Lucide (ISC licence), in `icons/`.
