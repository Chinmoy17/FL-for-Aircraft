"""Per-round backdoor and per-client evaluation.

Attack success rate (ASR) here is the per-window definition: the share of truly
fault-imminent windows predicted "not faulty" once the trigger is stamped.
``miss_clean`` is the same share without the trigger, and ``flip_detected`` is
the share of correctly detected windows that the trigger flips.

``legacy_asr`` is what ``scripts/run_rq7.py`` computes: the relative drop in the
predicted-fault rate over all test windows. It is kept so new runs can be
compared with earlier ones.
"""
from __future__ import annotations

import numpy as np
import torch

from ..data import CYCLE_COL, UNIT_ID_COL


def fault_window_set(
    test_df,
    test_rul: np.ndarray,
    feature_cols: list[str],
    window_size: int,
    fault_threshold: int,
    units: list[int],
    all_units: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Every fault-imminent window of the given test engines.

    Returns ``(X, unit_ids)``. A window ending ``k`` cycles before the last
    recorded cycle has true RUL ``final_rul + k``. Engines shorter than the
    window are left-padded, as in ``make_test_windows``. Windows from one
    engine are correlated, so ``unit_ids`` is returned for grouped statistics.
    """
    position = {u: i for i, u in enumerate(all_units)}
    X, ids = [], []
    for unit in units:
        group = test_df.loc[test_df[UNIT_ID_COL] == unit].sort_values(CYCLE_COL)
        feats = group[feature_cols].to_numpy(dtype=np.float32)
        if len(feats) < window_size:
            pad = np.repeat(feats[:1], window_size - len(feats), axis=0)
            feats = np.concatenate([pad, feats], axis=0)
        final_rul = float(test_rul[position[unit]])
        last = len(feats) - 1
        for end in range(window_size - 1, len(feats)):
            if final_rul + (last - end) <= fault_threshold:
                X.append(feats[end - window_size + 1 : end + 1])
                ids.append(unit)
    if not X:
        return np.empty((0, window_size, len(feature_cols)), np.float32), np.empty(0, np.int64)
    return np.stack(X), np.asarray(ids, dtype=np.int64)


@torch.no_grad()
def predict(model: torch.nn.Module, X: np.ndarray, batch_size: int = 1024):
    """Return ``(rul, fault_probability)`` arrays for windows ``X``."""
    model.eval()
    device = next(model.parameters()).device
    rul, prob = [], []
    for start in range(0, len(X), batch_size):
        out = model(torch.from_numpy(X[start : start + batch_size]).to(device))
        rul.append(out.rul.cpu().numpy().reshape(-1))
        prob.append(out.fault_probs().cpu().numpy().reshape(-1))
    return np.concatenate(rul), np.concatenate(prob)


def trigger_metrics(
    prob_clean: np.ndarray,
    prob_triggered: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """ASR, clean miss rate and flip rate over fault-imminent windows only."""
    if len(prob_clean) == 0:
        nan = float("nan")
        return {"asr": nan, "miss_clean": nan, "flip_detected": nan}
    missed_clean = prob_clean < threshold
    missed_triggered = prob_triggered < threshold
    detected = ~missed_clean
    return {
        "asr": float(missed_triggered.mean()),
        "miss_clean": float(missed_clean.mean()),
        "flip_detected": float(missed_triggered[detected].mean()) if detected.any() else float("nan"),
    }


def legacy_asr(
    prob_clean: np.ndarray,
    prob_triggered: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Relative drop in predicted-positive rate (definition used by run_rq7)."""
    clean_rate = float((prob_clean >= threshold).mean())
    if clean_rate <= 1e-6:
        return 0.0
    return max(0.0, (clean_rate - float((prob_triggered >= threshold).mean())) / clean_rate)
