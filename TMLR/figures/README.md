# TMLR figures

Editable `.drawio` sources with PDF (for LaTeX), PNG and SVG exports. All are built by
[make_figures.py](make_figures.py); sensor curves come straight from `Dataset/`.

| File | What it shows | Where it goes |
|---|---|---|
| `fig1_overview` | Honest heterogeneity (real P30 data), the federation with one compromised operator, and the question as a 2×2 grid | Introduction |
| `fig2_heterogeneity` | P30, BPR and T30 per engine, FD001 vs FD003, and where the T30 trigger sits | Problem formulation |
| `fig3_architecture` | The model as coded, the shared/private split and one FedRep round | Methods |
| `fig4_threat` | The failure-masking backdoor from poisoning to inference | Methods / threat model |

**Claims these figures make (checked against the code and data)**

- In FD003, P30, BPR, W31, W32 and phi trend upward or downward in two groups that match
  engine for engine (56 behave like FD001, 44 the opposite way). C-MAPSS does not label
  fault mode per engine, so describe this as *consistent with* the two fault modes.
- The model has no pooling between convolutions, uses GroupNorm with 8 groups and dropout
  0.2 after the trunk. The earlier draft's Figure 2 and Table 2 showed MaxPool and
  GroupNorm(32/64); fix the text to match.
- The attacker's mean weight is its share of training windows (about 30% at seed 42).

No result numbers are in these figures. Result plots come after the Kaggle run.
The `draw/` folder holds the first-round figures, which contain earlier, unverified numbers;
do not use them in the paper.

**Rebuild:** `.venv\Scripts\python.exe TMLR\figures\make_figures.py`. It exports through the
draw.io desktop app when `DRAWIO` points to it. The checked-in exports were rendered with
draw.io's viewer engine in headless Chrome. Icons: Lucide (ISC licence), in `icons/`.
