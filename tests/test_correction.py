"""Tests des méthodes de correction (TLSRF, TransRF) et de leurs briques."""
import numpy as np
import pytest

from transfer_forest.contracts import Context, check_proba, make_forest
from transfer_forest.methods import make_method
from transfer_forest.methods.correction import _onehot, _WeightedForest, dcov_weights

K = 3
NAMES = ["TLSRF", "TransRF"]


def _u_centered(D):
    n = len(D)
    U = D - D.sum(0) / (n - 2) - D.sum(1)[:, None] / (n - 2) + D.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(U, 0)
    return U


def test_dcov_egale_la_formule_complete():
    """<A, B̃> = <Ã, B̃> : le raccourci donne l'estimateur sans biais complet."""
    rng = np.random.default_rng(0)
    X, R = rng.normal(size=(60, 3)), rng.normal(size=(60, 4))
    R[:, 0] += X[:, 0]
    B = _u_centered(np.linalg.norm(R[:, None] - R[None], axis=2))
    full = [(_u_centered(np.abs(x[:, None] - x[None])) * B).sum() / (60 * 57) for x in X.T]
    np.testing.assert_allclose(dcov_weights(X, R), np.maximum(full, 0))


def test_dcov_voit_une_dependance_non_lineaire():
    x = np.random.default_rng(1).uniform(-1, 1, 400)
    noise = np.random.default_rng(2).normal(size=(400, 1))
    assert dcov_weights(x[:, None], (x ** 2)[:, None])[0] > 20 * dcov_weights(x[:, None], noise)[0]


def test_foret_ponderee():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(300, 4))
    y = (X[:, 0] > 0).astype(np.int64)
    forest = _WeightedForest(20, 0).fit(X, _onehot(y, 2), weights=[1, 1, 0, 1])
    assert all(2 not in tree[0] for tree in forest.trees)          # poids nul : jamais utilisée
    P = forest.predict(X)
    np.testing.assert_allclose(P.sum(axis=1), 1)                   # indicatrices -> probabilités
    assert (P.argmax(1) == y).mean() > 0.95


@pytest.fixture(scope="module")
def ctx_and_test():
    rng = np.random.default_rng(4)
    def data(n, shift):
        y = rng.integers(0, K, n).astype(np.int64)
        return rng.normal(size=(n, 4)) + y[:, None] * 2.0 + shift, y
    (Xs, ys), (Xt, yt) = data(1500, 0.0), data(900, 1.5)
    rf = make_forest(0, 20).fit(Xs, ys)
    return Context(Xs, ys, Xt[:150], yt[:150], Xt[:0], rf, K, 0, n_trees=20), Xt[150:], yt[150:]


@pytest.mark.parametrize("name", NAMES)
def test_probas_valides_source_intacte_deterministe(name, ctx_and_test):
    ctx, Xte, yte = ctx_and_test
    before = [e.tree_.value.copy() for e in ctx.rf_src.estimators_]
    P = make_method(name).fit(ctx).predict_proba(Xte)
    check_proba(P, len(Xte), K)
    assert all(np.array_equal(v, e.tree_.value) for v, e in zip(before, ctx.rf_src.estimators_))
    assert np.array_equal(P, make_method(name).fit(ctx).predict_proba(Xte))
    src_err = (ctx.rf_src.predict(Xte) != yte).mean()
    assert (P.argmax(1) != yte).mean() < src_err                   # corrige le décalage
