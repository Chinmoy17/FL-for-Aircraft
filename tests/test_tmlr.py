"""Tests for the TMLR runner's additions: norm clipping and backdoor evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from fl_aircraft.data import CYCLE_COL, UNIT_ID_COL
from fl_aircraft.eval.backdoor import fault_window_set, legacy_asr, trigger_metrics
from fl_aircraft.fl.robust_aggregators import make_norm_clipping_aggregator
from fl_aircraft.fl.server import ClientUpdate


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
