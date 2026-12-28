# TMLR figures (draw.io)

| Figure | Editable source | Vector, for LaTeX | Raster | Web |
|---|---|---|---|---|
| Fig. 1: overview | [fig1_overview.drawio](fig1_overview.drawio) | [PDF](fig1_overview.pdf) | [PNG](fig1_overview.png) (4800×2580) | [SVG](fig1_overview.svg) |
| Fig. 2: threat model | [fig2_threat_model.drawio](fig2_threat_model.drawio) | [PDF](fig2_threat_model.pdf) | [PNG](fig2_threat_model.png) (4800×2160) | [SVG](fig2_threat_model.svg) |

Use the PDFs in the paper: `\includegraphics[width=\textwidth]{figures/draw/fig1_overview.pdf}`.

## What each figure says

**Fig. 1: overview.** It sets up the problem and previews the answer.

- **(a) Operator federation.** Four operators, each with 50 engines. Operators 1–2 hold FD001 (HPC wear only), operators 3–4 hold FD003 (HPC and fan wear), and operator 3 is the attacker. Only updates cross the silo boundary.
- **(b) Where each remedy acts in one round.**
  - ① Reweighting changes the server weights ω_k.
  - ② FedProx adds a proximal term to the local objective.
  - ③ FedRep splits the model into a shared φ and private ψ_k.
  - ④ Krum replaces the averaging rule.
  - Colour shows which heterogeneity a remedy targets: indigo for benign, red for adversarial.
- **(c) One fix per axis.** Benign gain (✓/✗) and backdoor attack success (ASR) for FedAvg, FedRep, Krum and FedRep + Krum.

**Fig. 2: threat model.** It explains the failure-masking backdoor and why the composed defense works.

- ①–③ Operator 3 stamps the T30 trigger, relabels the window as healthy, and trains honestly on the poisoned data.
- ④ The mean (FedAvg and FedRep) blends δ₃ into φ, while Krum usually does not pick it.
- ⑤ At an honest operator, the private head ψ_k still reads a poisoned φ, so the failure is missed. With Krum on φ, the alarm is raised.
- The clean-set monitor cannot see the attack.

## Where the content comes from

- Model split φ / ψ_k, two-phase training, and only φ being sent: `src/fl_aircraft/fl/personalised.py`.
- FedProx term: `src/fl_aircraft/fl/client.py`.
- Krum and the per-coordinate rules: `src/fl_aircraft/fl/robust_aggregators.py`.
- Attacks and the trigger (T30, last cycle, −3.5σ, p = 0.3, RUL ← 125, fault ← 0): `src/fl_aircraft/fl/poisoning.py`.
- Partition (FD001 + FD003, 2 × 50 engines each, attacker = client 3): EAAI draft §3.

## Numbers to refresh after the final reruns

The figures use the EAAI-draft 5-seed values (N = 4, one attacker). Update them if the validation-split or Kaggle reruns change the numbers.

| Where | Value | Source |
|---|---|---|
| Fig. 1(c), Fig. 2 | ASR: FedAvg 94.9%, FedRep 63.3%, Krum 6.4%, FedRep + Krum 2.8% | Tables 12, 15, 17 |
| Fig. 2 monitor | Clean RMSE 16.9 (backdoor) vs 16.6 (no attack), FedAvg | Table 12 |
| Fig. 1(c) ✓/✗ | Krum ✗ because its clean RMSE (18.65) is worse than FedAvg (16.59); FedRep + Krum ✓ while staying personalised, at about +1.8 RMSE vs FedRep | Tables 12, 17 |

## Illustrative elements (not data)

- The fault-mode mix bars in Fig. 1(a): the FD003 50/50 split shows that two modes are present, not measured proportions.
- The T30 trace in Fig. 2 is schematic. The trigger position and size match the attack, but the trace is not a real engine. Swap in a real trace later if you like.
- "δ₃ usually not picked" is inferred from Krum's low ASR. Confirm it with Krum selection counts before you claim it in the text.

## Editing

- Open the `.drawio` files at app.diagrams.net (File → Open from → Device).
- All shapes, labels, icons and arrows are native and editable.
- Each panel is a container, so moving a panel moves its contents.
- Arrows are attached to their shapes. The chart trace in Fig. 2 is a set of free polylines.
- Fonts: Helvetica (Arial on Windows), at least 22 units. At full text width (6.5 in), that prints at about 6.5 pt or larger.

## Verification and limits

- XML parses, IDs are unique, and every parent, source and target exists.
- The files were rendered with the official draw.io viewer engine (`viewer-static.min.js`) in local headless Chrome. There were no errors and no unattached edges, and the exports come from that render.
- I did not open the files in the draw.io web editor itself.
- The SVG uses draw.io's usual HTML-text labels (foreignObject): fine in browsers, not in Inkscape or the LaTeX `svg` package. Use the PDF for LaTeX.
- Icons: [Lucide](https://lucide.dev), ISC licence, embedded inline.
