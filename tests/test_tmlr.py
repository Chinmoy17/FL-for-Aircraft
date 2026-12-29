"""Tests for the TMLR runner's additions: norm clipping and backdoor evaluation."""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest
import torch

from fl_aircraft.data import CYCLE_COL, UNIT_ID_COL, Normalizer
from fl_aircraft.eval.backdoor import fault_window_set, legacy_asr, trigger_metrics
from fl_aircraft.fl.robust_aggregators import (
    make_geometric_median_aggregator,
    make_nnm_aggregator,
    make_norm_clipping_aggregator,
)
from fl_aircraft.fl.server import ClientUpdate

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))


def _updates(*values):
    return [
        ClientUpdate(client_id=f"c{i}", state_dict={"w": torch.tensor([v, 0.0])}, n_samples=1)
        for i, v in enumerate(values)
    ]


def test_norm_clipping_bounds_outlier_by_median_and_advances_reference():
    agg = make_norm_clipping_aggregator({"w": torch.zeros(2)})
    # Norms 1, 1, 1, 9 -> median 1, so the outlier contributes as -1.
    assert agg(_updates(1.0, 1.0, 1.0, -9.0))["w"].tolist() == pytest.approx([0.5, 0.0])
    # Deltas are now measured from 0.5: all equal, so nothing is clipped.
    assert agg(_updates(2.5, 2.5, 2.5, 2.5))["w"].tolist() == pytest.approx([2.5, 0.0])


def test_trigger_metrics_count_windows_not_rate_drop():
    # Four fault-imminent windows: one already missed; the trigger flips one more.
    clean = np.array([0.9, 0.9, 0.9, 0.1])
    triggered = np.array([0.1, 0.9, 0.9, 0.1])
    m = trigger_metrics(clean, triggered)
    assert m["asr"] == pytest.approx(0.5)
    assert m["miss_clean"] == pytest.approx(0.25)
    assert m["flip_detected"] == pytest.approx(1 / 3)
    assert legacy_asr(clean, triggered) == pytest.approx(1 / 3)


def test_fault_window_set_keeps_only_fault_imminent_windows():
    df = pd.DataFrame({
        UNIT_ID_COL: [1] * 6 + [2] * 2,
        CYCLE_COL: list(range(1, 7)) + [1, 2],
        "f": np.arange(8, dtype=float),
    })
    # Unit 1: final RUL 28, windows end at cycles 4..6 -> RUL 30, 29, 28; earlier ends exceed 30.
    # Unit 2: shorter than the window, so left-padded to a single window.
    X, ids = fault_window_set(df, np.array([28.0, 5.0]), ["f"], window_size=3,
                              fault_threshold=30, units=[1, 2], all_units=[1, 2])
    assert ids.tolist() == [1, 1, 1, 2]
    assert X[0, :, 0].tolist() == [1.0, 2.0, 3.0]
    assert X[-1, :, 0].tolist() == [6.0, 6.0, 7.0]


def test_normalizer_scales_sensors_within_each_condition_but_not_op_settings():
    df = pd.DataFrame({"condition": [0, 0, 1, 1], "os_1": [0.0, 0.0, 10.0, 10.0],
                       "s_3": [1.0, 3.0, 101.0, 103.0]})
    norm = Normalizer.fit(df, ["os_1", "s_3"])
    out = norm.transform(df)
    assert out["s_3"].tolist() == pytest.approx([-1.0, 1.0, -1.0, 1.0])
    assert out["os_1"].tolist() == pytest.approx([-1.0, -1.0, 1.0, 1.0])
    # A condition the client never saw falls back to its overall statistics.
    unseen = norm.transform(pd.DataFrame({"condition": [9], "os_1": [5.0], "s_3": [52.0]}))
    assert unseen["s_3"].tolist() == pytest.approx([0.0])


def test_nnm_mixes_nearest_updates_before_the_inner_rule():
    mixed = []
    make_nnm_aggregator(lambda u: mixed.extend(x.state_dict["w"][0].item() for x in u) or {})(
        _updates(0.0, 1.0, 2.0, 30.0))
    # Each update becomes the mean of its 3 nearest, itself included.
    assert mixed == pytest.approx([1.0, 1.0, 1.0, 11.0])


def test_geometric_median_resists_an_outlier():
    out = make_geometric_median_aggregator()(_updates(1.0, 1.0, 1.0, -99.0))
    assert out["w"].tolist() == pytest.approx([1.0, 0.0], abs=1e-4)


def test_honest_averages_exclude_every_attacker(monkeypatch):
    import run_tmlr

    keys = ("rmse", "nasa", "f1", "auprc", "pooled_rmse", "asr", "miss_clean", "flip_detected",
            "aw_asr", "aw_miss_clean", "aw_flip_detected", "rul_shift", "legacy_asr")
    per_client = {f"client_{i}": {k: float(i) for k in keys} for i in range(1, 7)}
    monkeypatch.setattr(run_tmlr, "ATTACKERS", ("client_4", "client_5"))
    row = run_tmlr.combine(per_client)
    assert row["honest_aw_asr"] == pytest.approx((1 + 2 + 3 + 6) / 4)
    assert row["attacker_aw_asr"] == pytest.approx(4.5)
