"""Scénario S2 : Landmine (Duke), détection de mines, coupé comme dans Segev et al. (2017).

29 champs de mines (Xue, Liao, Carin, Krishnapuram, JMLR 2007). Un exemple est un objet
détecté dans un champ, décrit par 9 variables issues de capteurs ; classe 1 = mine, classe 0 =
leurre (fausse alerte). Environ 6 % de mines : la note est le BER.

    source : champs 1 à 15, fortement végétalisés ;
    cible  : champs 16 à 29, terrain nu ou désert.

Pas de groupes : le test est tiré au hasard dans la cible, stratifié, comme chez Segev.

Données : LandmineData.zip (Duke, http://people.ee.duke.edu/~lcarin/LandmineData.zip), dont le
fichier LandmineData.mat est placé dans data/landmine/. Il contient deux tableaux de cellules,
`feature` (n_i x 9 par champ) et `label` (n_i x 1 par champ).
"""
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from transfer_forest.contracts import Scenario, check_scenario

DATA_FILE = Path(__file__).parents[2] / "data" / "landmine" / "LandmineData.mat"
N_SOURCE_FIELDS = 15                              # champs 1 à 15 : source, 16 à 29 : cible
FEATURE_KEYS = ("feature", "features", "X")
LABEL_KEYS = ("label", "labels", "Y")


def _cells(mat: dict, keys: tuple[str, ...]) -> np.ndarray:
    """Le tableau de cellules (un élément par champ) rangé sous l'un des noms de `keys`."""
    for key in keys:
        if key in mat:
            return np.asarray(mat[key]).ravel()
    raise KeyError(f"aucun de {keys} dans le fichier .mat (variables trouvées : "
                   f"{[k for k in mat if not k.startswith('__')]})")


def read_fields(path: Path = DATA_FILE) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Les (X, y) de chaque champ : X float64 (n_i, 9), y int64 (n_i,) avec 1 = mine."""
    mat = loadmat(path)
    X_cells, y_cells = _cells(mat, FEATURE_KEYS), _cells(mat, LABEL_KEYS)
    if len(X_cells) != len(y_cells):
        raise ValueError(f"{len(X_cells)} champs de variables, {len(y_cells)} champs d'étiquettes")
    X = [np.asarray(x, dtype=np.float64) for x in X_cells]
    y = [(np.asarray(v).ravel() > 0).astype(np.int64) for v in y_cells]     # 0/1 ou -1/+1
    return X, y


def load_s2(path: Path = DATA_FILE) -> list[Scenario]:
    X, y = read_fields(path)
    if len(X) != 29:
        raise ValueError(f"S2 : 29 champs attendus, {len(X)} trouvés")
    Xs, ys = np.vstack(X[:N_SOURCE_FIELDS]), np.concatenate(y[:N_SOURCE_FIELDS])
    Xt, yt = np.vstack(X[N_SOURCE_FIELDS:]), np.concatenate(y[N_SOURCE_FIELDS:])
    scn = Scenario(name="S2", family="S2", Xs=Xs, ys=ys, Xt=Xt, yt=yt,
                   class_names=("leurre", "mine"),
                   feature_names=tuple(f"feature{i}" for i in range(1, Xs.shape[1] + 1)),
                   metric="ber", critical_class=1,
                   params={"n_source_fields": N_SOURCE_FIELDS})
    check_scenario(scn)
    return [scn]
