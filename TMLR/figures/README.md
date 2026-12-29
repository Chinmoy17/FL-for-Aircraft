# TMLR figures

Editable `.drawio` sources with PDF (for LaTeX) and PNG exports, built by
[make_figures.py](make_figures.py). Sensor curves come from `Dataset/`, activations in
Figure 3 from the trained FedAvg model in `results/06_non_iid/`, and the numbers in
Figures 1 and 4 from `results/tmlr/` and `results/tmlr_rules/`.

| File | What it shows | In the paper |
|---|---|---|
| `fig1_overview` | Turbofan and the two P30 patterns, the federation with one compromised operator, attack results | Figure 1 |
| `fig2_heterogeneity` | Schematic turbofan with fault and sensor locations; P30, BPR and T30 per engine; the trigger | Figure 2 |
| `fig3_architecture` | The network as stacked feature maps (real signals on the front planes), fully connected layers, and one FedRep round | Figure 3 |
| `fig4_threat` | The backdoor: poisoning, mean vs NNM + Krum, and the result at an honest operator | Figure 4 |
| `fig5_results` (matplotlib, [../make_results.py](../make_results.py)) | ASR by round, and ASR vs RMSE | Figure 5 |
| `fig6_robustness` (matplotlib, [../make_results.py](../make_results.py)) | ASR by server rule in the three settings, and by compromised operator | Figure 6 |

**Shared visual language** (colors in [palette.py](palette.py), used by all scripts): coffee =
shared representation φ, caramel = private heads ψ, brick = attacker and trigger, sage =
defense, espresso/terracotta = the two degradation signatures.

**Appendix data figures** (`fig_a1_data`, `fig_a2_sensors`, `fig_a3_conditions`) are drawn from
the raw files by [make_eda_figures.py](make_eda_figures.py), following
`notebooks/01_eda_cmapss.ipynb`.

**Claims these figures make (checked against the code and data)**

- In FD003, P30, BPR, W31, W32 and phi trend upward or downward in two groups that match
  engine for engine (56 behave like FD001, 44 the opposite way). C-MAPSS does not label
  fault mode per engine, so describe this as *consistent with* the two fault modes.
- The turbofan is a schematic, not to scale.
- Model update vectors in Figure 4 are schematic.
- Figure 3 uses test engine 150 (11 cycles left); the model predicts 18 cycles and p = 0.99.

The `draw/` folder holds first-round figures with old, unverified numbers; do not use them.

**Rebuild** (from the repo root):

```powershell
python TMLR\make_results.py                            # tables + Figures 5-6 (needs matplotlib)
python TMLR\figures\make_eda_figures.py                # appendix data figures
.venv\Scripts\python.exe TMLR\figures\make_figures.py  # Figures 1-4, exported by draw.io Desktop
& "$env:LOCALAPPDATA\Programs\research-tools\build-paper.ps1" TMLR\main.tex -Previews
```

The script reports text that overlaps other text or shapes. Icons: Lucide (ISC licence), in `icons/`.
