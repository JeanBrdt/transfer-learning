"""Tests du moteur : le fichier de coût d'une famille de plusieurs scénarios."""
from itertools import islice

import pandas as pd

from transfer_forest import run as engine
from transfer_forest.data.s0_synthetic import make_s0
from transfer_forest.scoring import timing_table
from transfer_forest.splits import draws


def run_small(monkeypatch, tmp_path, shifts):
    """Le moteur sur quelques scénarios S0, 1 graine et les seules références : quelques secondes."""
    monkeypatch.setattr(engine, "load_scenarios", lambda family: [make_s0(s) for s in shifts])
    monkeypatch.setattr(engine, "draws", lambda scn, reserve: islice(draws(scn, reserve), 1))
    monkeypatch.setattr(engine, "characterize", lambda scn, reserve: {"scenario": scn.name})  # 9 s, inutile ici
    return engine.run("S0", methods=[], n_jobs=1, out=tmp_path)


def test_famille_de_plusieurs_scenarios(monkeypatch, tmp_path):
    results = run_small(monkeypatch, tmp_path, ["a", "e"])
    family = pd.read_csv(tmp_path / "S0_timing.csv", index_col=0)
    one = pd.read_csv(tmp_path / "S0a_timing.csv", index_col=0)
    assert list(family.columns) == list(one.columns)
    # calculé sur toutes les lignes réunies, pas comme la moyenne des moyennes de chaque scénario
    expected = timing_table(results).rename_axis(family.index.name)
    pd.testing.assert_frame_equal(family, expected, check_exact=False)


def test_famille_d_un_seul_scenario(monkeypatch, tmp_path):
    run_small(monkeypatch, tmp_path, ["a"])
    assert (tmp_path / "S0a_timing.csv").exists()
    assert not (tmp_path / "S0_timing.csv").exists()
