"""Tests du scénario S2 (Landmine) : lecture du .mat, découpage source / cible, données réelles."""
import numpy as np
import pytest
from scipy.io import savemat

from transfer_forest.data import load_scenarios
from transfer_forest.data.s2_landmine import DATA_FILE, N_SOURCE_FIELDS, load_s2
from transfer_forest.splits import budgets, split_target


def faux_mat(path, labels_pm1=False):
    """Un fichier au format de LandmineData.mat : 29 champs de 9 variables, ~6 % de mines."""
    rng = np.random.default_rng(0)
    features, labels = np.empty((1, 29), dtype=object), np.empty((1, 29), dtype=object)
    for i in range(29):
        n = 400 + 10 * i
        y = (rng.random(n) < 0.06).astype(float)
        y[:2] = (0.0, 1.0)                                         # les deux classes dans chaque champ
        features[0, i] = rng.normal(size=(n, 9)) + y[:, None]
        labels[0, i] = (2 * y - 1 if labels_pm1 else y).reshape(-1, 1)
    savemat(path, {"feature": features, "label": labels})
    return features, labels


@pytest.mark.parametrize("labels_pm1", [False, True])
def test_lecture_et_decoupage_des_champs(tmp_path, labels_pm1):
    path = tmp_path / "LandmineData.mat"
    features, _ = faux_mat(path, labels_pm1)
    [scn] = load_s2(path)
    n_source = sum(len(features[0, i]) for i in range(N_SOURCE_FIELDS))
    n_cible = sum(len(features[0, i]) for i in range(N_SOURCE_FIELDS, 29))
    assert (scn.n_S, len(scn.yt), scn.K, scn.d) == (n_source, n_cible, 2, 9)
    assert scn.metric == "ber" and scn.class_names[scn.critical_class] == "mine"
    assert scn.groups_t is None
    assert set(np.unique(scn.ys)) == set(np.unique(scn.yt)) == {0, 1}   # étiquettes -1/+1 ramenées à 0/1
    np.testing.assert_array_equal(scn.Xs[:3], features[0, 0][:3])         # le champ 1 ouvre la source
    np.testing.assert_array_equal(scn.Xt[:3], features[0, N_SOURCE_FIELDS][:3])


def test_fichier_incomplet(tmp_path):
    path = tmp_path / "court.mat"
    cells = np.empty((1, 3), dtype=object)
    for i in range(3):
        cells[0, i] = np.zeros((5, 1))
    savemat(path, {"feature": cells, "label": cells})
    with pytest.raises(ValueError):
        load_s2(path)


@pytest.mark.skipif(not DATA_FILE.exists(), reason="LandmineData.mat absent de data/landmine/")
def test_scenario_s2_donnees_reelles():
    [scn] = load_scenarios("S2")
    assert (scn.n_S, len(scn.yt), scn.K, scn.d, scn.metric) == (8535, 6285, 2, 9, "ber")
    assert 0.03 < scn.ys.mean() < 0.10 and 0.03 < scn.yt.mean() < 0.10    # environ 6 % de mines
    reserve, test = split_target(scn)
    assert len(np.intersect1d(reserve, test)) == 0
    assert max(budgets(scn, len(reserve)).values()) <= len(reserve)       # le budget à 20 % tient dans la réserve
