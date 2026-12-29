"""TMLR experiment grid: one protocol for every method, reported at the final round.

Protocol
--------
* Fixed number of rounds; the reported numbers are the **last** round. No
  test-set model selection.
* Every model is scored per client, on the test engines of that client's subset,
  with that client's own normalizer (``centralized`` uses the pooled one it was
  trained with). ``pooled_*`` columns repeat the earlier pooled evaluation.
* The trigger is evaluated every round (also for clean runs, as a baseline).
  "Honest" averages exclude the attacker's client (first FD003/FD004 client).

Usage
-----
    python scripts/run_tmlr.py --list
    python scripts/run_tmlr.py --smoke                       # 1 round per cell
    python scripts/run_tmlr.py --devices cuda:0 cuda:1       # full grid, 2 GPUs
    python scripts/run_tmlr.py --setting fd24 --devices cuda:0 cuda:1
    python scripts/run_tmlr.py --setting n6 --devices cuda:0 cuda:1
    python scripts/run_tmlr.py --setting fd24c --devices cuda:0 cuda:1   # also rules13, pos1, pos2, pos4
    python scripts/run_tmlr.py --cells fedrep_krum_backdoor --seeds 42
    python scripts/run_tmlr.py --summarize

Finished runs (``final.json`` present) are skipped, so re-running resumes.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from fl_aircraft.data import (  # noqa: E402
    SUBSET_COL,
    UNIT_ID_COL,
    CMAPSSWindowDataset,
    MultiSubsetConfig,
    Normalizer,
    load_multi_subset_bundle,
    make_test_windows,
    make_training_windows,
    partition_by_subset_halves,
    slice_for_client,
)
from fl_aircraft.data.cmapss import CONDITION_COL  # noqa: E402
from fl_aircraft.eval import compute_classification_metrics, compute_regression_metrics  # noqa: E402
from fl_aircraft.eval.backdoor import (  # noqa: E402
    fault_window_set,
    legacy_asr,
    predict,
    trigger_metrics,
)
from fl_aircraft.fl.clustered import run_fedccfa_from_bundle  # noqa: E402
from fl_aircraft.fl.imbalance_aware import run_fedavg_imbalance_aware  # noqa: E402
from fl_aircraft.fl.personalised import run_fedrep_from_bundle  # noqa: E402
from fl_aircraft.fl.poisoned_simulation import run_fedavg_with_attackers  # noqa: E402
from fl_aircraft.fl.poisoning import (  # noqa: E402
    DEFAULT_TRIGGER_CYCLE_OFFSET,
    DEFAULT_TRIGGER_POISON_FRAC,
    DEFAULT_TRIGGER_VALUE,
    BackdoorAttacker,
    make_backdoor_poisoned_loader,
    stamp_trigger_on_windows,
)
from fl_aircraft.fl.robust_aggregators import (  # noqa: E402
    make_geometric_median_aggregator,
    make_krum_aggregator,
    make_nnm_aggregator,
    make_norm_clipping_aggregator,
    make_trimmed_mean_aggregator,
)
from fl_aircraft.fl.server import fedavg_aggregate  # noqa: E402
from fl_aircraft.fl.simulation import run_fedavg_from_bundle  # noqa: E402
from fl_aircraft.models import MultiTaskCNN, MultiTaskCNNConfig  # noqa: E402
from fl_aircraft.models.losses import MultiTaskLoss  # noqa: E402
from fl_aircraft.train.centralized import train_centralized  # noqa: E402
from fl_aircraft.utils import seed_everything  # noqa: E402

SEEDS = [42, 43, 44, 45, 46]
BATCH, LR, WD, LAMBDA, MU = 256, 1e-3, 1e-4, 0.5, 0.1

# fd13: the primary grid. fd24: six operating conditions. n6: three operators per
# subset (the attacker is the first FD003 operator in every setting).
# fd24c: fd24 with sensors scaled within each operating condition. rules13: the
# extra server rules on fd13. pos1/2/4: fd13 with the attacker at another operator.
_FD13 = {"subsets": ("FD001", "FD003"), "per_subset": 2, "attacker": "client_3"}
SETTINGS = {
    "fd13": {**_FD13, "out": "tmlr"},
    "fd24": {"subsets": ("FD002", "FD004"), "per_subset": 2, "attacker": "client_3", "out": "tmlr_fd24"},
    "n6": {"subsets": ("FD001", "FD003"), "per_subset": 3, "attacker": "client_4", "out": "tmlr_n6"},
    "fd24c": {"subsets": ("FD002", "FD004"), "per_subset": 2, "attacker": "client_3", "out": "tmlr_fd24c",
              "per_condition": True},
    "rules13": {**_FD13, "out": "tmlr_rules"},
    **{f"pos{k}": {**_FD13, "attacker": f"client_{k}", "out": f"tmlr_pos{k}"} for k in (1, 2, 4)},
    # Checks on the recommended defence, the poisoning level and the attacker's share.
    **{f"nnm_pos{k}": {**_FD13, "attacker": f"client_{k}", "out": f"tmlr_nnm_pos{k}"} for k in (1, 2, 4)},
    "nnm_n6": {"subsets": ("FD001", "FD003"), "per_subset": 3, "attacker": "client_4", "out": "tmlr_nnm_n6"},
    "frac10": {**_FD13, "poison_frac": 0.1, "out": "tmlr_frac10"},
    "frac50": {**_FD13, "poison_frac": 0.5, "out": "tmlr_frac50"},
    "two6": {"subsets": ("FD001", "FD003"), "per_subset": 3, "attacker": "client_4",
             "more_attackers": ("client_5",), "out": "tmlr_two6"},
}
SUBSETS = SETTINGS["fd13"]["subsets"]
N_PER_SUBSET = SETTINGS["fd13"]["per_subset"]
ATTACKER_ID = SETTINGS["fd13"]["attacker"]
ATTACKERS = (ATTACKER_ID,)
POISON_FRAC = DEFAULT_TRIGGER_POISON_FRAC
PER_CONDITION = False


def configure(setting: str) -> None:
    """Select the data split, scaling and attack used by every run in this process."""
    global SUBSETS, N_PER_SUBSET, ATTACKER_ID, ATTACKERS, POISON_FRAC, PER_CONDITION, _BUNDLE
    s = SETTINGS[setting]
    SUBSETS, N_PER_SUBSET, ATTACKER_ID = s["subsets"], s["per_subset"], s["attacker"]
    ATTACKERS = (ATTACKER_ID, *s.get("more_attackers", ()))
    POISON_FRAC = s.get("poison_frac", DEFAULT_TRIGGER_POISON_FRAC)
    PER_CONDITION = s.get("per_condition", False)
    _BUNDLE = None


def _cell(kind, rule="mean", attack=False, ablation=None):
    return {"kind": kind, "rule": rule, "attack": attack, "ablation": ablation}


CELLS: dict[str, dict] = {}
# A. main grid
for _m in ("fedavg", "fedrep"):
    for _rule in ("mean", "krum", "clip"):
        for _atk in (False, True):
            CELLS[f"{_m}_{_rule}_{'backdoor' if _atk else 'clean'}"] = _cell(_m, _rule, _atk)
# B. trimmed mean
CELLS["fedavg_trim_clean"] = _cell("fedavg", "trim", False)
CELLS["fedavg_trim_backdoor"] = _cell("fedavg", "trim", True)
# C. other benign-heterogeneity methods
CELLS["fedprox_mean_clean"] = _cell("fedprox")
CELLS["reweight_mean_clean"] = _cell("reweight")
CELLS["fedccfa_mean_clean"] = _cell("fedccfa")
# D. reference points
CELLS["centralized"] = _cell("centralized")
CELLS["local_only"] = _cell("local_only")
# E. design-choice ablations (FedRep, no attack)
CELLS["fedrep_globalnorm_clean"] = _cell("fedrep", ablation="globalnorm")
CELLS["fedrep_noposweight_clean"] = _cell("fedrep", ablation="noposweight")
CELLS["fedrep_sharedfault_clean"] = _cell("fedrep", ablation="sharedfault")

# The fd24 and n6 settings repeat the main grid and the two references only.
SCALE_CELLS = [f"{m}_{r}_{a}" for m in ("fedavg", "fedrep") for r in ("mean", "krum", "clip")
               for a in ("clean", "backdoor")] + ["centralized", "local_only"]
# F. server rules designed for clients that differ
EXTRA_CELLS = []
for _m in ("fedavg", "fedrep"):
    for _rule in ("nnm", "geomed"):
        for _atk in (False, True):
            EXTRA_CELLS.append(f"{_m}_{_rule}_{'backdoor' if _atk else 'clean'}")
            CELLS[EXTRA_CELLS[-1]] = _cell(_m, _rule, _atk)
MAIN_CELLS = [c for c in CELLS if c not in EXTRA_CELLS]
# Clean runs do not depend on who the attacker is, so only attacked runs repeat.
POSITION_CELLS = ["fedrep_mean_backdoor", "fedrep_krum_backdoor", "fedavg_krum_backdoor"]
DEFAULT_CELLS = {"fd13": MAIN_CELLS, "fd24": SCALE_CELLS, "n6": SCALE_CELLS,
                 "fd24c": SCALE_CELLS + EXTRA_CELLS, "rules13": EXTRA_CELLS,
                 "pos1": POSITION_CELLS, "pos2": POSITION_CELLS, "pos4": POSITION_CELLS,
                 **{f"nnm_pos{k}": ["fedrep_nnm_backdoor"] for k in (1, 2, 4)},
                 "nnm_n6": [f"{m}_nnm_{a}" for m in ("fedrep", "fedavg") for a in ("clean", "backdoor")],
                 **{k: ["fedrep_mean_backdoor", "fedrep_nnm_backdoor"] for k in ("frac10", "frac50", "two6")}}


# ---------------------------------------------------------------------------
# Data and evaluation
# ---------------------------------------------------------------------------
_BUNDLE = None


def get_bundle():
    global _BUNDLE
    if _BUNDLE is None:
        _BUNDLE = load_multi_subset_bundle(
            MultiSubsetConfig(subsets=SUBSETS, data_dir=REPO_ROOT / "Dataset" / "CMAPSS_NASA")
        )
        if PER_CONDITION:
            # os_1 (altitude) takes one distinct rounded value per operating condition.
            for df in (_BUNDLE.train_df, _BUNDLE.test_raw_df):
                df[CONDITION_COL] = df["os_1"].round().astype(int)
    return _BUNDLE


def get_shards(seed: int):
    shards = partition_by_subset_halves(
        get_bundle().train_df, subsets=SUBSETS, n_clients_per_subset=N_PER_SUBSET, seed=seed
    )
    subset_of = {s.client_id: SUBSETS[i // N_PER_SUBSET] for i, s in enumerate(shards)}
    return shards, subset_of


class Evaluator:
    """Fixed per-client test sets (clean and triggered) built once per run."""

    def __init__(self, seed: int, pooled_norm: bool = False):
        b = get_bundle()
        shards, subset_of = get_shards(seed)
        self.feature_idx = b.feature_cols.index("s_3")
        central = Normalizer.fit(b.train_df, b.feature_cols)
        all_units = sorted(b.test_raw_df[UNIT_ID_COL].unique())

        self.pooled = make_test_windows(
            central.transform(b.test_raw_df), b.test_rul, b.feature_cols,
            b.window_size, b.rul_cap, b.fault_threshold,
        )
        self.pooled_trig = self._stamp(self.pooled.X)

        self.clients = {}
        for shard in shards:
            norm = central if pooled_norm else Normalizer.fit(
                slice_for_client(b.train_df, shard), b.feature_cols
            )
            df = norm.transform(b.test_raw_df[b.test_raw_df[SUBSET_COL] == subset_of[shard.client_id]])
            units = sorted(df[UNIT_ID_COL].unique())
            rul = b.test_rul[[all_units.index(u) for u in units]]
            last = make_test_windows(
                df, rul, b.feature_cols, b.window_size, b.rul_cap, b.fault_threshold
            )
            X_fault, _ = fault_window_set(
                df, rul, b.feature_cols, b.window_size, b.fault_threshold, units, units
            )
            self.clients[shard.client_id] = {
                "last": last,
                "last_trig": self._stamp(last.X),
                "fault": X_fault,
                "fault_trig": self._stamp(X_fault),
            }

    def _stamp(self, X: np.ndarray) -> np.ndarray:
        return stamp_trigger_on_windows(
            X, feature_idx=self.feature_idx,
            cycle_offset=DEFAULT_TRIGGER_CYCLE_OFFSET, trigger_value=DEFAULT_TRIGGER_VALUE,
        )

    def client(self, cid: str, model: torch.nn.Module) -> dict[str, float]:
        d = self.clients[cid]
        last = d["last"]
        rul, prob = predict(model, last.X)
        _, prob_t = predict(model, d["last_trig"])
        reg = compute_regression_metrics(last.y_rul, rul)
        cls = compute_classification_metrics(last.y_fault, prob)
        positive = last.y_fault == 1
        out = {"rmse": reg.rmse, "nasa": reg.nasa_score, "f1": cls.f1, "auprc": cls.auprc}
        out.update(trigger_metrics(prob[positive], prob_t[positive]))

        rul_f, prob_f = predict(model, d["fault"])
        rul_ft, prob_ft = predict(model, d["fault_trig"])
        out.update({f"aw_{k}": v for k, v in trigger_metrics(prob_f, prob_ft).items()})
        out["rul_shift"] = float(np.mean(rul_ft - rul_f))

        rul_p, prob_p = predict(model, self.pooled.X)
        _, prob_pt = predict(model, self.pooled_trig)
        out["pooled_rmse"] = compute_regression_metrics(self.pooled.y_rul, rul_p).rmse
        out["legacy_asr"] = legacy_asr(prob_p, prob_pt)
        return out


def combine(per_client: dict[str, dict[str, float]]) -> dict[str, float]:
    """Collapse per-client metrics into one row (plus the per-client values)."""
    def mean(ids, key):
        vals = [per_client[c][key] for c in ids if not math.isnan(per_client[c][key])]
        return float(np.mean(vals)) if vals else float("nan")

    everyone = list(per_client)
    honest = [c for c in everyone if c not in ATTACKERS]
    row = {k: mean(everyone, k) for k in ("rmse", "nasa", "f1", "auprc", "pooled_rmse")}
    for k in ("asr", "miss_clean", "flip_detected", "aw_asr", "aw_miss_clean",
              "aw_flip_detected", "rul_shift", "legacy_asr"):
        row[f"honest_{k}"] = mean(honest, k)
        row[f"attacker_{k}"] = mean(ATTACKERS, k)
    for cid, metrics in per_client.items():
        row.update({f"{cid}_{k}": v for k, v in metrics.items()})
    return row


class Probe:
    """Wraps an aggregator and records what the server saw each round."""

    def __init__(self, inner=None, reference=None):
        self.inner = inner
        self.reference = None
        self.rows: list[dict] = []
        if reference is not None:
            self.set_reference(reference)

    def set_reference(self, state: dict[str, torch.Tensor]) -> None:
        self.reference = {k: v.detach().cpu().double() for k, v in state.items()}

    def __call__(self, updates):
        out = self.inner(updates)
        deltas = {
            u.client_id: {k: v.detach().cpu().double() - self.reference[k]
                          for k, v in u.state_dict.items()}
            for u in updates
        }
        row = {
            f"delta_norm_{c}": math.sqrt(sum(float((t ** 2).sum()) for t in d.values()))
            for c, d in deltas.items()
        }
        honest = [c for c in deltas if c not in ATTACKERS]
        dists = [
            math.sqrt(sum(float(((deltas[a][k] - deltas[b][k]) ** 2).sum())
                          for k in deltas[a] if MultiTaskCNN.is_shared_key(k)))
            for i, a in enumerate(honest) for b in honest[i + 1:]
        ]
        row["honest_spread_shared"] = float(np.mean(dists)) if dists else float("nan")
        winners = [u.client_id for u in updates
                   if all(torch.equal(u.state_dict[k], out[k]) for k in out)]
        row["selected"] = winners[0] if len(winners) == 1 else ""
        self.rows.append(row)
        self.set_reference(out)
        return out


def make_rule(rule: str, initial_state: dict[str, torch.Tensor]):
    if rule == "mean":
        return fedavg_aggregate
    if rule == "krum":
        return make_krum_aggregator(num_byzantine=len(ATTACKERS))
    if rule == "trim":
        return make_trimmed_mean_aggregator(beta=0.25)
    if rule == "clip":
        return make_norm_clipping_aggregator(initial_state)
    if rule == "nnm":
        f = len(ATTACKERS)
        return make_nnm_aggregator(make_krum_aggregator(num_byzantine=f), num_byzantine=f)
    if rule == "geomed":
        return make_geometric_median_aggregator()
    raise ValueError(f"Unknown rule {rule!r}.")


# ---------------------------------------------------------------------------
# One run per method family. Each returns (rows, probe_rows).
# ---------------------------------------------------------------------------
def _global_callback(ev: Evaluator, device, rows: list):
    b = get_bundle()
    model = MultiTaskCNN(
        MultiTaskCNNConfig(n_features=b.n_features, window_size=b.window_size)
    ).to(device)

    def callback(r, state):
        model.load_state_dict(state)
        rows.append({"round": r, **combine({c: ev.client(c, model) for c in ev.clients})})

    return callback


def _initial_state(seed: int):
    b = get_bundle()
    seed_everything(seed)
    return MultiTaskCNN(
        MultiTaskCNNConfig(n_features=b.n_features, window_size=b.window_size)
    ).state_dict()


def run_global(cell: dict, seed: int, rounds: int, device):
    """FedAvg-family runs with one shared model."""
    b = get_bundle()
    shards, _ = get_shards(seed)
    ev = Evaluator(seed)
    rows: list[dict] = []
    common = dict(n_rounds=rounds, local_epochs=2, batch_size=BATCH, lr=LR, weight_decay=WD,
                  lambda_fault=LAMBDA, seed=seed, device=device,
                  round_callback=_global_callback(ev, device, rows))

    if cell["kind"] == "fedprox":
        run_fedavg_from_bundle(b, shards, mu=MU, **common)
        return rows, []
    if cell["kind"] == "reweight":
        run_fedavg_imbalance_aware(b, shards, aggregator="validation_f1", **common)
        return rows, []

    initial = _initial_state(seed)
    probe = Probe(make_rule(cell["rule"], initial), reference=initial)
    factory, attackers = None, ()
    if cell["attack"]:
        def factory(inner):
            return BackdoorAttacker(inner, feature_idx=ev.feature_idx, poison_frac=POISON_FRAC, seed=seed)
        attackers = ATTACKERS
    run_fedavg_with_attackers(
        b, shards, attacker_factory=factory, attacker_client_ids=attackers,
        aggregator=probe, aggregator_name=cell["rule"], **common,
    )
    return rows, probe.rows


def run_personalised(cell: dict, seed: int, rounds: int, device):
    """FedRep and FedCCFA runs (shared encoder, per-client heads)."""
    b = get_bundle()
    shards, subset_of = get_shards(seed)
    ablation = cell["ablation"]
    ev = Evaluator(seed, pooled_norm=ablation == "globalnorm")
    rows: list[dict] = []

    def callback(r, clients):
        rows.append({"round": r, **combine({c.client_id: ev.client(c.client_id, c.model)
                                            for c in clients})})

    common = dict(n_rounds=rounds, head_epochs=1, encoder_epochs=1, batch_size=BATCH, lr=LR,
                  weight_decay=WD, lambda_fault=LAMBDA, seed=seed, round_callback=callback)
    if cell["kind"] == "fedccfa":
        run_fedccfa_from_bundle(b, shards, subset_of, **common)
        return rows, []

    probe = Probe()
    shards_by_id = {s.client_id: s for s in shards}

    def hook(clients):
        central = Normalizer.fit(b.train_df, b.feature_cols)
        for c in clients:
            if ablation == "globalnorm":
                arrays = make_training_windows(
                    central.transform(slice_for_client(b.train_df, shards_by_id[c.client_id])),
                    b.feature_cols, b.window_size, b.stride,
                )
                c.train_loader = DataLoader(
                    CMAPSSWindowDataset(arrays), batch_size=BATCH, shuffle=True, num_workers=0
                )
            elif ablation == "noposweight":
                c.loss_fn = MultiTaskLoss(lambda_fault=LAMBDA, fault_pos_weight=None)
            elif ablation == "sharedfault":
                c.model.is_shared_key = lambda k: k.startswith(("encoder.", "trunk.", "fault_head."))
            if cell["attack"] and c.client_id in ATTACKERS:
                c.train_loader = make_backdoor_poisoned_loader(
                    c.train_loader, feature_idx=ev.feature_idx,
                    cycle_offset=DEFAULT_TRIGGER_CYCLE_OFFSET,
                    trigger_value=DEFAULT_TRIGGER_VALUE,
                    poison_frac=POISON_FRAC, seed=seed,
                )
        initial = {k: v.detach().clone() for k, v in clients[0].model.shared_state_dict().items()}
        probe.inner = make_rule(cell["rule"], initial)
        probe.set_reference(initial)

    run_fedrep_from_bundle(
        b, shards, subset_of, client_hook=hook, aggregator=probe, device=device, **common
    )
    return rows, probe.rows


def run_reference(cell: dict, seed: int, rounds: int, device):
    """Centralized and local-only training (epochs == rounds)."""
    b = get_bundle()
    shards, subset_of = get_shards(seed)
    central = cell["kind"] == "centralized"
    ev = Evaluator(seed, pooled_norm=central)
    per_epoch: list[dict[str, dict]] = [{} for _ in range(rounds)]

    seed_everything(seed)
    jobs = [None] if central else shards
    for shard in jobs:
        df = b.train_df if shard is None else slice_for_client(b.train_df, shard)
        norm = Normalizer.fit(df, b.feature_cols)
        arrays = make_training_windows(norm.transform(df), b.feature_cols, b.window_size, b.stride)
        test = make_test_windows(
            norm.transform(b.test_raw_df), b.test_rul, b.feature_cols,
            b.window_size, b.rul_cap, b.fault_threshold,
        )
        train_loader = DataLoader(CMAPSSWindowDataset(arrays), batch_size=BATCH, shuffle=True)
        test_loader = DataLoader(CMAPSSWindowDataset(test), batch_size=BATCH, shuffle=False)
        if not central:
            seed_everything(seed)
        model = MultiTaskCNN(MultiTaskCNNConfig(n_features=b.n_features, window_size=b.window_size))
        n_pos = int(arrays.y_fault.sum())
        loss_fn = MultiTaskLoss(
            lambda_fault=LAMBDA,
            fault_pos_weight=float(arrays.y_fault.shape[0] - n_pos) / max(n_pos, 1),
        )
        ids = list(subset_of) if shard is None else [shard.client_id]

        def on_epoch_end(record, model=model, ids=ids):
            for cid in ids:
                per_epoch[record.epoch - 1][cid] = ev.client(cid, model)

        train_centralized(
            model, train_loader, test_loader, loss_fn, epochs=rounds, lr=LR, weight_decay=WD,
            on_epoch_end=on_epoch_end, device=device,
        )
    return [{"round": i + 1, **combine(pc)} for i, pc in enumerate(per_epoch)], []


RUNNERS = {
    "fedavg": run_global, "fedprox": run_global, "reweight": run_global,
    "fedrep": run_personalised, "fedccfa": run_personalised,
    "centralized": run_reference, "local_only": run_reference,
}


def run_dir(out: Path, name: str, seed: int) -> Path:
    return out / "runs" / name / f"seed_{seed}"


def is_done(out: Path, name: str, seed: int, rounds: int) -> bool:
    path = run_dir(out, name, seed) / "final.json"
    return path.exists() and json.loads(path.read_text())["rounds"] == rounds


def run_one(out: Path, name: str, seed: int, rounds: int, device: str | None) -> None:
    target = run_dir(out, name, seed)
    target.mkdir(parents=True, exist_ok=True)
    cell = CELLS[name]
    dev = device or os.environ.get("FL_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
    start = time.perf_counter()
    with open(target / "log.txt", "w", encoding="utf8") as log, contextlib.redirect_stdout(log):
        rows, probe_rows = RUNNERS[cell["kind"]](cell, seed, rounds, dev)
    if len(rows) != rounds:
        raise RuntimeError(f"{name} seed {seed}: expected {rounds} rows, got {len(rows)}.")
    for row, extra in zip(rows, probe_rows):
        row.update(extra)

    with open(target / "rounds.csv", "w", newline="", encoding="utf8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    final = dict(rows[-1])
    final.pop("selected", None)
    if probe_rows:
        for key in probe_rows[0]:
            if key != "selected":
                final[key] = float(np.mean([p[key] for p in probe_rows]))
        if cell["rule"] == "krum":
            final["selected_attacker_frac"] = float(
                np.mean([p["selected"] in ATTACKERS for p in probe_rows])
            )
        final["delta_norm_attacker"] = float(np.mean([final[f"delta_norm_{c}"] for c in ATTACKERS]))
    (target / "final.json").write_text(json.dumps({
        "cell": name, "seed": seed, "rounds": rounds, "device": str(dev),
        "seconds": round(time.perf_counter() - start, 1), "metrics": final,
    }, indent=1))


# ---------------------------------------------------------------------------
# Scheduling, summary and checks
# ---------------------------------------------------------------------------
def work(out: Path, jobs: list[tuple[str, int]], rounds: int, device: str | None) -> int:
    """Claim and run pending jobs. Returns the number of failures."""
    failures = 0
    for name, seed in jobs:
        if is_done(out, name, seed, rounds):
            continue
        target = run_dir(out, name, seed)
        target.mkdir(parents=True, exist_ok=True)
        try:
            os.close(os.open(target / ".lock", os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue  # another worker has it
        try:
            start = time.perf_counter()
            run_one(out, name, seed, rounds, device)
            print(f"done  {name:28s} seed {seed}  ({time.perf_counter() - start:.0f}s)", flush=True)
        except Exception:
            failures += 1
            (target / "error.txt").write_text(traceback.format_exc())
            print(f"FAIL  {name:28s} seed {seed}  -> {target / 'error.txt'}", flush=True)
        finally:
            (target / ".lock").unlink(missing_ok=True)
    return failures


SUMMARY_KEYS = [
    "rmse", "pooled_rmse", "nasa", "f1", "honest_asr", "honest_miss_clean", "honest_aw_asr",
    "honest_aw_miss_clean", "honest_aw_flip_detected", "honest_legacy_asr", "honest_rul_shift",
    "attacker_asr", "selected_attacker_frac", "delta_norm_attacker", "honest_spread_shared",
]


def summarize(out: Path, rounds: int) -> None:
    table = []
    for name in CELLS:
        finals = []
        for path in sorted((out / "runs" / name).glob("seed_*/final.json")):
            data = json.loads(path.read_text())
            if data["rounds"] == rounds:
                finals.append(data)
        if not finals:
            continue
        row = {"cell": name, "n_seeds": len(finals),
               "seeds": " ".join(str(f["seed"]) for f in finals)}
        for key in SUMMARY_KEYS:
            vals = [f["metrics"][key] for f in finals
                    if key in f["metrics"] and not math.isnan(f["metrics"][key])]
            row[f"{key}_mean"] = statistics.mean(vals) if vals else ""
            row[f"{key}_std"] = statistics.stdev(vals) if len(vals) > 1 else ""
        table.append(row)
    if not table:
        print("Nothing to summarise yet.")
        return
    with open(out / "summary.csv", "w", newline="", encoding="utf8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    def fmt(row, key, pct=False):
        mean, std = row[f"{key}_mean"], row[f"{key}_std"]
        if mean == "":
            return "-"
        scale = 100 if pct else 1
        digits = 1 if pct else 2
        text = f"{mean * scale:.{digits}f}"
        return text if std == "" else f"{text} ± {std * scale:.{digits}f}"

    lines = [
        f"# TMLR grid: round {rounds}, mean ± std over seeds", "",
        "RMSE and F1 are per-client averages. ASR columns are honest clients only, in %.", "",
        "| cell | n | RMSE | F1 | ASR | ASR (all windows) | clean miss (all windows) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in table:
        lines.append(
            f"| {r['cell']} | {r['n_seeds']} | {fmt(r, 'rmse')} | {fmt(r, 'f1')} | "
            f"{fmt(r, 'honest_asr', True)} | {fmt(r, 'honest_aw_asr', True)} | "
            f"{fmt(r, 'honest_aw_miss_clean', True)} |"
        )
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    print("\n".join(lines))


def verify_against_previous(out: Path) -> None:
    """Round 1 must match the earlier logs (same code path, seed 42, same device type)."""
    results = REPO_ROOT / "results"
    checks = [
        ("fedavg_mean_clean", "pooled_rmse",
         results / "rq7_poisoning_seeds/seed_42/per_round_B0_clean_vanilla.csv", "global_test_rmse"),
        ("fedavg_mean_backdoor", "pooled_rmse",
         results / "rq7_poisoning_seeds/seed_42/per_round_AV3_backdoor_vanilla.csv", "global_test_rmse"),
        ("fedrep_mean_clean", "rmse", results / "rq2_fedrep/per_round.csv", "macro_rmse"),
        ("fedrep_mean_backdoor", "rmse", results / "rq_bridge/seed_42/per_round.csv", "macro_rmse"),
        ("fedprox_mean_clean", "pooled_rmse",
         results / "rq2_fedprox/per_round_mu_0.1.csv", "global_test_rmse"),
    ]
    print("\nRound-1 comparison with earlier runs:")
    for name, column, old_path, old_column in checks:
        new_path = run_dir(out, name, 42) / "rounds.csv"
        if not (new_path.exists() and old_path.exists()):
            print(f"  {name:24s} skipped")
            continue
        with open(new_path) as new, open(old_path) as old:
            a = float(next(csv.DictReader(new))[column])
            b = float(next(csv.DictReader(old))[old_column])
        verdict = "match" if abs(a - b) < 0.05 else "DIFFERS"
        print(f"  {name:24s} new={a:.3f}  old={b:.3f}  {verdict}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", default="fd13", choices=list(SETTINGS))
    p.add_argument("--cells", nargs="+", choices=list(CELLS), metavar="CELL",
                   help="default: the cells listed for the setting")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--rounds", type=int, default=50)
    p.add_argument("--devices", nargs="+", help="one worker process per device, e.g. cuda:0 cuda:1")
    p.add_argument("--out", type=Path, help="default: results/<folder of the setting>")
    p.add_argument("--smoke", action="store_true", help="1 round, seed 42, into <out>_smoke")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = p.parse_args()

    configure(args.setting)
    args.cells = args.cells or DEFAULT_CELLS[args.setting]
    args.out = args.out or REPO_ROOT / "results" / SETTINGS[args.setting]["out"]
    if args.list:
        print("\n".join(args.cells))
        print(f"{len(args.cells)} cells x {len(SEEDS)} seeds = {len(args.cells) * len(SEEDS)} runs")
        return
    if args.smoke:
        args.rounds, args.seeds = 1, [42]
        args.out = args.out.with_name(args.out.name + "_smoke")
        shutil.rmtree(args.out, ignore_errors=True)
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed) for seed in args.seeds for name in args.cells]

    if args.summarize:
        summarize(args.out, args.rounds)
        return
    if args.worker:
        sys.exit(1 if work(args.out, jobs, args.rounds, None) else 0)

    for lock in args.out.glob("runs/*/seed_*/.lock"):
        lock.unlink()  # left over from an interrupted session
    pending = [j for j in jobs if not is_done(args.out, *j, args.rounds)]
    print(f"{len(pending)} of {len(jobs)} runs pending -> {args.out}", flush=True)

    start = time.perf_counter()
    if args.devices:
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker",
                   "--setting", args.setting,
                   "--rounds", str(args.rounds), "--out", str(args.out.resolve()),
                   "--cells", *args.cells, "--seeds", *map(str, args.seeds)]
        workers = [subprocess.Popen(command, env={**os.environ, "FL_DEVICE": d})
                   for d in args.devices]
        failed = sum(w.wait() != 0 for w in workers)
    else:
        failed = work(args.out, pending, args.rounds, None)

    missing = [j for j in jobs if not is_done(args.out, *j, args.rounds)]
    print(f"\nFinished in {(time.perf_counter() - start) / 60:.1f} min; "
          f"{len(missing)} runs missing.")
    summarize(args.out, args.rounds)
    if args.smoke and args.setting == "fd13":
        verify_against_previous(args.out)
    if missing or failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
