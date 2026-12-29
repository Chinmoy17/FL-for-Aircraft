# Project status (29 December 2026)

## The study in brief

- **What:** predict how many flights a jet engine has left (RUL), and whether it is close to failure.
- **Why federated:** operators can't share raw engine data, so each trains locally and a server combines the model updates.
- **Two problems:** operators' engines fail in different ways, and one operator may poison the model.

| Term | Meaning |
|---|---|
| FedAvg | one shared model; the server averages the updates |
| FedRep | shared body, but each operator keeps its own output layer (head) |
| Backdoor | the attacker teaches the model that a specific sensor value means "healthy" |
| Missed failures | share of failing test windows called healthy when that value is present |
| Krum | server keeps only the one most typical update |
| Mixing + Krum | updates are first averaged with their nearest neighbours, then Krum |
| RMSE | prediction error in flight cycles (lower is better) |
| Data | NASA C-MAPSS: FD001/FD002 have one fault type, FD003/FD004 two; FD002/FD004 have six flight conditions |

## Original questions (RQ1–RQ7)

| # | Question | Status |
|---|---|---|
| RQ1 | What if operators have different sensors? | Not done |
| RQ2 | How to combine updates when operators differ? | **Done, in the paper** |
| RQ3 | Which sensors drive a prediction? | Exploratory only (3 engines, 1 seed) |
| RQ4 | What if engine behaviour drifts over time? | Not done |
| RQ5 | Does validation bias matter when operators differ? | Not done (only reweighting by validation score, under RQ2) |
| RQ6 | Can private data leak from the updates? | Not done |
| RQ7 | Can a malicious operator be stopped? | **Done, in the paper** |

## What we can answer with data

Three settings: **A** = FD001+FD003, 4 operators; **B** = FD002+FD004, 4 operators; **C** = FD001+FD003, 6 operators.
Five seeds each, scored at the final round.

**1. Does plain federation help when operators differ?** Not clearly.

| RMSE | A | B | C |
|---|---|---|---|
| Training alone | 16.5 | 18.1 | 17.2 |
| FedAvg | 17.0 | 18.6 | 16.1 |
| FedRep | 15.5 | 16.5 | 14.9 |
| All data pooled (reference) | 15.2 | 17.5 | 15.2 |

**2. Do private heads (FedRep) fix it?** Yes. FedRep beats FedAvg by 1.5, 2.1 and 1.2 cycles, all statistically significant. It is close to or better than pooling all data.

**3. Do other fixes work?** (A only) FedProx 16.7, reweighting 17.0, clustered heads 15.5. Only clustered heads match FedRep.

**4. Can a poisoned operator hide failures?** Yes, and normal error metrics barely change.

| Missed failures | A | B | C |
|---|---|---|---|
| FedAvg, no attack | 12% | 18% | 10% |
| FedAvg, attacked | 94% | 96% | 70% |

**5. Does FedRep protect?** Only partly, and not reliably.

| Missed failures | A | B | C |
|---|---|---|---|
| FedRep, no attack | 7% | 14% | 10% |
| FedRep, attacked | 80% | 92% | 18% |

It also depends on which operator is compromised (A): operator 1: 31%, 2: 29%, 3: 80%, 4: 65%.

**6. Which server rule protects FedRep?** Mixing + Krum does best.

| Missed failures, attacked | A | B | C |
|---|---|---|---|
| Plain average | 80% | 92% | 18% |
| Clipping | 42% | 67% | 18% |
| Geometric median | 40% | 61% | not tested |
| Krum | 13% | 28% | 13% |
| Mixing + Krum | **12%** | **16%** | not tested |

**7. What does protection cost (RMSE, no attack)?**
Krum: +2.1, +1.5, +2.2 cycles (in A and C mostly paid by the FD003 operators). Mixing + Krum: +0.8 in A and B.

**8. What about cruder attacks (flipped labels, scaled gradients, two colluders)?** Tested only with the earlier protocol, in setting A. Kept in the appendix.

**Design checks (A):** sharing sensor statistics lowers RMSE by 0.8; removing class weighting raises missed failures from 6% to 23% (no attack, no trigger).

## What we cannot answer

- Whether this holds on real fleet data or another dataset.
- Whether an attacker who adapts to the defense can get past it.
- Why private heads don't protect (we have a guess, not a test).

## What is done

| Step | State |
|---|---|
| Earlier work: baselines, RQ2, RQ3, RQ7; two journal submissions; arXiv | Done |
| Checked old claims against code; new protocol (final round, per operator) | Done |
| 445 training runs on Kaggle | Done |
| TMLR draft structure and figures | Done |
| Results, abstract and discussion rewrite | Done, except parts waiting for the final run |
| Final run (below) | Code ready, to run |

## Next run (65 runs, about 1 GPU-hour)

| Test | Question it answers | Runs |
|---|---|---|
| Mixing + Krum, attacker at operators 1, 2 and 4 | Does the recommended defense work wherever the attacker is? | 15 |
| Mixing + Krum, six operators | Does it hold, and at what cost, with more operators? | 20 |
| Poisoning 10% and 50% of the attacker's windows | Do the findings depend on attack strength? | 20 |
| Two attackers out of six | Does the attacker's share explain the 18% in C? | 10 |

## Your to-do

- Co-author approval, and an OpenReview profile for each author.
- Complete the Tallat reference.
- Decide whether to drop the sensor-attribution appendix (recommended).
