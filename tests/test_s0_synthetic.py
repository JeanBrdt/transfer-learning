"""Tests du scénario S0 (banc d'essai synthétique)."""
import numpy as np
import pytest

from transfer_forest.contracts import check_scenario
from transfer_forest.data import load_scenarios
from transfer_forest.data.s0_synthetic import SHIFTS, ZONE, in_zone, make_s0
from transfer_forest.splits import budgets, split_target


def test_six_scenarios_valides():
    scenarios = load_scenarios("S0")
    assert [s.name for s in scenarios] == ["S0a", "S0b", "S0c", "S0d", "S0e", "S0f"]
    for scn in scenarios:
        check_scenario(scn)
        assert scn.family == "S0" and (scn.n_S, len(scn.yt), scn.K, scn.d) == (2000, 2000, 2, 2)


def test_budgets_du_protocole():
    for scn in load_scenarios("S0"):
        reserve, _ = split_target(scn)
        assert max(budgets(scn, len(reserve)).values()) == 400      # 20 % de n_S, réserve de 1 000


def test_reproductible():
    a, b = make_s0("d"), make_s0("d")
    assert np.array_equal(a.Xt, b.Xt) and np.array_equal(a.yt, b.yt)
    assert not np.array_equal(a.Xt, make_s0("d", seed=1).Xt)


@pytest.mark.parametrize("shift", SHIFTS)
def test_intensite_nulle_redonne_la_source(shift):
    scn = make_s0(shift, 0.0)
    assert np.array_equal(scn.yt, in_zone(scn.Xt, ZONE).astype(np.int64))
    assert abs(scn.yt.mean() - scn.ys.mean()) < 0.03


def test_translation_deplace_la_zone_de_d():
    scn = make_s0("a", 0.25)
    shift = scn.Xt[scn.yt == 1].mean(axis=0) - scn.Xs[scn.ys == 1].mean(axis=0)
    assert np.allclose(shift, [0.25, 0], atol=0.02)


def test_division_vide_le_milieu():
    scn = make_s0("b", 0.25)
    x1 = scn.Xt[scn.yt == 1, 0]
    assert not ((x1 > 0.4) & (x1 < 0.6)).any()                      # rien entre les deux morceaux
    assert (x1 < 0.4).any() and (x1 > 0.6).any()


def test_dilatation_agrandit_la_zone():
    scn = make_s0("c", 0.5)
    assert 2.0 < scn.yt.mean() / scn.ys.mean() < 2.5                 # aire × 1,5² = 2,25


def test_rotation_incline_la_zone():
    scn = make_s0("d", 45.0)
    pos = scn.Xt[scn.yt == 1]
    assert np.corrcoef(pos.T)[0, 1] > 0.4                            # x1 et x2 montent ensemble
    assert abs(scn.yt.mean() - scn.ys.mean()) < 0.03                 # même aire


def test_proportions_changent_la_part_de_positifs():
    scn = make_s0("e", 0.35)
    assert abs(scn.yt.mean() - (scn.ys.mean() + 0.35)) < 0.005
    assert np.array_equal(scn.yt, in_zone(scn.Xt, ZONE).astype(np.int64))   # même concept


def test_selection_change_les_points_pas_le_concept():
    scn = make_s0("f", 0.7)
    near = lambda X: (np.linalg.norm(X - [0.75, 0.65], axis=1) < 0.2).mean()
    assert near(scn.Xt) > 3 * near(scn.Xs)
    assert np.array_equal(scn.yt, in_zone(scn.Xt, ZONE).astype(np.int64))
