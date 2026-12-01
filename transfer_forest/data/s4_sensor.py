"""Scénario S4 : Gas Sensor Array Drift (UCI, id 224).

13 910 mesures décrites par 128 variables issues de 16 capteurs, 6 gaz.
La coupe est temporelle, pour étudier la dérive sur une période de 36 mois :
    source : lots 1–2, mesures des 10 premiers mois ( 1 689 exemples) ;
    cible  : lots 3–10, mesures des mois 11 à 36    (12 221 exemples).
Tous les mois ne sont pas représentés dans les lots.

Données : les dix fichiers batchN.dat (format svmlight) de l'archive UCI, compressés en
batchN.dat.gz dans data/gas_sensor_drift/ ; scikit-learn les lit directement.
"""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file

from transfer_forest.contracts import Scenario, check_scenario

DATA_DIR = Path(__file__).parents[2] / "data" / "gas_sensor_drift"
SOURCE_BATCHES = (1, 2)
TARGET_BATCHES = tuple(range(3, 11))
# Ordre des étiquettes UCI 1..6, recodées en 0..5 pour le pipeline.
CLASS_NAMES = ("Éthanol", "Éthylène", "Ammoniac", "Acétaldéhyde", "Acétone", "Toluène")


def load_s4() -> list[Scenario]:
    features, labels, batches = [], [], []
    for batch in SOURCE_BATCHES + TARGET_BATCHES:
        X, y = load_svmlight_file(str(DATA_DIR / f"batch{batch}.dat.gz"),
                                 n_features=128, dtype=np.float64, zero_based=False)
        features.append(X.toarray())
        labels.append(y.astype(np.int64) - 1)
        batches.append(np.full(len(y), batch, dtype=np.int64))
    X = np.concatenate(features)
    y = np.concatenate(labels)
    src = np.isin(np.concatenate(batches), SOURCE_BATCHES)

    scn = Scenario(name="S4", family="S4",
                   Xs=X[src], ys=y[src],
                   Xt=X[~src], yt=y[~src],
                   class_names=CLASS_NAMES,
                   feature_names=tuple(f"x{i}" for i in range(1, 129)),
                   metric="ber", params={"source_batches": SOURCE_BATCHES,
                                         "target_batches": TARGET_BATCHES})
    check_scenario(scn)
    return [scn]
