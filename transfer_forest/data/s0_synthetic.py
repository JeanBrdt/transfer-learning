"""Scénario S0 : banc d'essai synthétique, des points dans le carré [0, 1]².

Deux classes : « dedans » si le point tombe dans une zone, « dehors » sinon. La zone de
référence est un rectangle centré de 0,5 × 0,3 (15 % de points dedans) ; un rectangle plutôt
qu'un disque, pour que la rotation change quelque chose. La source tire 2 000 points uniformes
étiquetés par cette zone ; la cible en tire 2 000 autres après l'un des six décalages :

    S0a  translation   la zone glisse de d vers la droite              d = 0,25  (d dans [0 ; 0,5])
    S0b  division      la zone est coupée en deux moitiés gauche et droite,
                       écartées de g                                   g = 0,25
    S0c  dilatation    la zone est agrandie d'un facteur 1 + s         s = 0,5   (côtés × 1,5)
    S0d  rotation      la zone tourne de θ autour de son centre        θ = 45°   (θ dans [0 ; 90°])
    S0e  proportions   même zone, la part de points dedans gagne q     q = 0,35  (15 % → 50 %)
    S0f  sélection     même zone, une part f des points cibles est tirée près du coin
                       haut droit de la zone (gaussienne, écart type 0,1)   f = 0,7

Les quatre premiers changent le concept, les deux derniers la distribution des points.
L'intensité 0 redonne toujours la source. Une zone est une liste de rectangles
(cx, cy, largeur, hauteur, angle en degrés), rangée dans params avec le décalage.
"""
import numpy as np

from transfer_forest.contracts import Scenario, check_scenario

N_S = N_T = 2000
SEED = 0
ZONE = ((0.5, 0.5, 0.5, 0.3, 0.0),)       # la zone de référence : un seul rectangle
FOCUS, FOCUS_SD = (0.75, 0.65), 0.1       # où se concentrent les points cibles de S0f
SHIFTS = {                                # décalage : (nom, intensité par défaut)
    "a": ("translation", 0.25),
    "b": ("division", 0.25),
    "c": ("dilatation", 0.5),
    "d": ("rotation", 45.0),
    "e": ("proportions", 0.35),
    "f": ("sélection", 0.7),
}


def in_zone(X: np.ndarray, zone) -> np.ndarray:
    """Vrai pour les points de X (n, 2) qui tombent dans l'un des rectangles de la zone."""
    inside = np.zeros(len(X), dtype=bool)
    for cx, cy, w, h, angle in zone:
        a = np.deg2rad(angle)
        u, v = X[:, 0] - cx, X[:, 1] - cy
        # coordonnées du point dans le repère du rectangle (rotation de -angle)
        inside |= (np.abs(u * np.cos(a) + v * np.sin(a)) <= w / 2) \
                  & (np.abs(-u * np.sin(a) + v * np.cos(a)) <= h / 2)
    return inside


def target_zone(shift: str, intensity: float):
    """La zone de la cible après le décalage."""
    (cx, cy, w, h, angle), = ZONE
    if shift == "a":
        return ((cx + intensity, cy, w, h, angle),)
    if shift == "b":
        return ((cx - w / 4 - intensity / 2, cy, w / 2, h, angle),
                (cx + w / 4 + intensity / 2, cy, w / 2, h, angle))
    if shift == "c":
        return ((cx, cy, w * (1 + intensity), h * (1 + intensity), angle),)
    if shift == "d":
        return ((cx, cy, w, h, angle + intensity),)
    return ZONE                           # e, f : le concept ne change pas


def points(rng, n: int, focus: float = 0.0) -> np.ndarray:
    """n points uniformes dans [0, 1]², dont une part focus tirée près de FOCUS (S0f)."""
    X = rng.random((n, 2))
    near = rng.random(n) < focus
    X[near] = np.clip(rng.normal(FOCUS, FOCUS_SD, (near.sum(), 2)), 0, 1)
    return X


def with_share(rng, n: int, zone, share: float) -> np.ndarray:
    """n points uniformes dont une part share dans la zone (S0e) : on en tire trop, puis on trie."""
    X = points(rng, 20 * n)
    inside = in_zone(X, zone)
    n_in = round(share * n)
    keep = np.r_[np.flatnonzero(inside)[:n_in], np.flatnonzero(~inside)[:n - n_in]]
    return X[rng.permutation(keep)]


def make_s0(shift: str, intensity: float | None = None, seed: int = SEED) -> Scenario:
    """Le scénario S0 d'un décalage (« a » à « f »), à l'intensité par défaut ou à une autre.

    La source ne dépend que de la graine : elle est la même pour les six décalages.
    """
    label, default = SHIFTS[shift]
    intensity = default if intensity is None else intensity
    rng_s, rng_t = (np.random.default_rng([seed, k]) for k in (0, 1))
    zone_t = target_zone(shift, intensity)

    Xs = points(rng_s, N_S)
    if shift == "e":
        Xt = with_share(rng_t, N_T, zone_t, in_zone(Xs, ZONE).mean() + intensity)
    else:
        Xt = points(rng_t, N_T, focus=intensity if shift == "f" else 0.0)

    name = f"S0{shift}" if intensity == default else f"S0{shift}_{intensity:g}"
    scn = Scenario(name=name, family="S0",
                   Xs=Xs, ys=in_zone(Xs, ZONE).astype(np.int64),
                   Xt=Xt, yt=in_zone(Xt, zone_t).astype(np.int64),
                   class_names=("dehors", "dedans"), feature_names=("x1", "x2"), metric="error",
                   params={"shift": label, "intensity": intensity, "seed": seed,
                           "zone_source": ZONE, "zone_target": zone_t})
    check_scenario(scn)
    return scn


def load_s0() -> list[Scenario]:
    return [make_s0(shift) for shift in SHIFTS]
