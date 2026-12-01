"""Tests du scénario S3 (MNIST : basse résolution 4x4 vers résolution normale)."""
import numpy as np

from transfer_forest.data import load_scenarios
from transfer_forest.data.s3_mnist import BLOCK_SIZE
from transfer_forest.splits import budgets, split_target


def test_scenario_s3():
    [scn] = load_scenarios("S3")
    assert (scn.n_S, len(scn.yt), scn.K, scn.d) == (10_000, 10_000, 10, 784)
    assert scn.metric == "error" and scn.critical_class is None
    assert scn.class_names == tuple(str(k) for k in range(10))
    assert 0.0 <= scn.Xs.min() and scn.Xs.max() <= 1.0
    assert 0.0 <= scn.Xt.min() and scn.Xt.max() <= 1.0
    # Source basse résolution : chaque bloc 4x4 est constant
    blocks_s = scn.Xs[:100].reshape(100, 28 // BLOCK_SIZE, BLOCK_SIZE, 28 // BLOCK_SIZE, BLOCK_SIZE)
    assert np.allclose(blocks_s.std(axis=(2, 4)), 0.0)
    # Cible résolution normale : variation à l'intérieur des blocs 4x4
    blocks_t = scn.Xt[:100].reshape(100, 28 // BLOCK_SIZE, BLOCK_SIZE, 28 // BLOCK_SIZE, BLOCK_SIZE)
    assert blocks_t.std(axis=(2, 4)).max() > 0.1


def test_s3_splits_and_budgets():
    [scn] = load_scenarios("S3")
    reserve, test = split_target(scn)
    assert len(reserve) == 5_000 and len(test) == 5_000
    assert not set(reserve) & set(test)
    b = budgets(scn, len(reserve))
    assert b == {0.01: 100, 0.02: 200, 0.05: 500, 0.10: 1000, 0.20: 2000}
