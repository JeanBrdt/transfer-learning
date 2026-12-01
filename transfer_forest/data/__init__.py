"""Annuaire des scénarios : le moteur ne les connaît que par leur nom.

Ajouter un scénario = ajouter son chargeur au dictionnaire ci-dessous.
"""
from transfer_forest.contracts import Scenario
from transfer_forest.data.s0_synthetic import load_s0
from transfer_forest.data.s1_letter import load_s1
from transfer_forest.data.s2_landmine import load_s2
from transfer_forest.data.s3_mnist import load_s3
from transfer_forest.data.s4_sensor import load_s4
from transfer_forest.data.s5_cmapss import load_s5
from transfer_forest.data.s6_hhar import load_s6

LOADERS = {"S0": load_s0, "S1": load_s1, "S2": load_s2, "S3": load_s3, "S4": load_s4,
           "S5": load_s5, "S6": load_s6}


def load_scenarios(name: str) -> list[Scenario]:
    """Une liste de scénarios : une famille peut en produire plusieurs (S0 en produit six)."""
    return LOADERS[name]()
