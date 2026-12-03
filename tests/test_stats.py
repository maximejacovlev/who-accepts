"""Sanity checks of the statistical helpers on synthetic data."""

import numpy as np

from models import within_client_auc, within_client_top
from abtest import n_per_arm


def test_within_client_auc_ignores_client_effect():
    # score that only encodes the client must have within-client AUC 0.5
    rng = np.random.default_rng(0)
    client = np.array(["A"] * 500 + ["B"] * 500)
    y = np.r_[rng.random(500) < .2, rng.random(500) < .6].astype(int)
    score = np.where(client == "A", .2, .6)
    assert abs(within_client_auc(y, score, client) - 0.5) < 1e-9


def test_perfect_ranking_captures_everything():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0])
    score = np.linspace(1, 0, 10)
    cap, prec = within_client_top(y, score, np.array(["A"] * 10), 0.2)
    assert cap == 1.0 and prec == 1.0


def test_sample_size_textbook_value():
    # 30% -> 35%, alpha .05, power .8: about 1,375 per arm (Cohen's h approximation)
    assert 1300 < n_per_arm(0.30, 0.35) < 1450
