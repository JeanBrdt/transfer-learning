"""Tests du scénario S4 (Gas Sensor Array Drift : lots 1-2 vers lots 3-10)."""
import numpy as np

from transfer_forest.data import load_scenarios
from transfer_forest.splits import budgets, split_target


def test_scenario_s4():
    [scn] = load_scenarios("S4")
    assert (scn.n_S, len(scn.yt), scn.K, scn.d) == (1689, 12221, 6, 128)
    assert scn.metric == "ber"
    assert set(np.unique(scn.ys)) == set(np.unique(scn.yt)) == set(range(6))


def test_s4_budgets_tiennent_dans_la_reserve():
    [scn] = load_scenarios("S4")
    reserve, _ = split_target(scn)
    assert list(budgets(scn, len(reserve)).values()) == [17, 34, 84, 169, 338]
