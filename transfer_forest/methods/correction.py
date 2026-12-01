"""Corriger la forêt source au lieu de la modifier (famille E de l'état de l'art).

    TLSRF    Li et Paul (2025), algorithme 4 : une forêt de correction apprise sur les résidus
             de la forêt source ; à chaque nœud, ses variables candidates sont tirées selon leur
             covariance de distance avec les résidus, mesurée sur l'autre moitié des exemples.
    TransRF  Gu, Han et Duan (2023), traduction de TransRF.R (github.com/yiiihan/TransRF) :
             quatre forêts cibles (cible seule, importances source, résidus, prédiction source
             comme variable), combinées par une régression linéaire apprise sur une validation.

Toutes deux n'utilisent que la forêt source (prédictions et importances) et les exemples cibles
étiquetés, jamais les données source.

Classification : la prédiction est le vecteur des K probabilités. Une forêt de régression sur
des étiquettes codées en indicatrices est une forêt de classification : la variance d'une
indicatrice, sommée sur les classes, est l'impureté de Gini, et la moyenne d'une feuille donne
les proportions de classes. Une seule forêt, _WeightedForest, sert donc aux deux méthodes.
"""
import numpy as np
from scipy.spatial.distance import cdist

from transfer_forest.contracts import Context, Method, full_proba
from transfer_forest.methods.segev import _route


# ---------------------------------------------------------------- covariance de distance

def dcov_weights(X: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Covariance de distance au carré entre chaque variable de X et les résidus R (n, K).

    Estimateur sans biais (U-centrage, Székely et Rizzo 2014 ; Huo et Székely 2016), ramené à 0
    s'il est négatif. Comme le U-centrage U(.) est une projection, il suffit de U-centrer la
    matrice des distances entre résidus : <U(A), U(B)> = <A, U(B)>.
    """
    n = len(R)
    b = cdist(R, R)                                               # distances entre résidus
    B = b - b.sum(0) / (n - 2) - b.sum(1)[:, None] / (n - 2) + b.sum() / ((n - 1) * (n - 2))
    np.fill_diagonal(B, 0)
    w = [(np.abs(x[:, None] - x[None, :]) * B).sum() / (n * (n - 3)) for x in X.T]
    return np.maximum(w, 0)


# ---------------------------------------------------------------- forêt à tirage pondéré

def _best_split(X: np.ndarray, Y: np.ndarray, feats: np.ndarray):
    """Meilleure coupure (variable, seuil) parmi feats, au sens de la réduction de variance de Y.

    None si aucune coupure ne réduit la variance (nœud pur, ou valeurs toutes égales).
    Maximiser n_L |ȳ_L|² + n_R |ȳ_R|² revient à minimiser la somme des variances des deux fils.
    """
    n = len(Y)
    if n < 2:
        return None
    order = np.argsort(X[:, feats], axis=0)                       # (n, m)
    xs = np.take_along_axis(X[:, feats], order, axis=0)
    S = np.cumsum(Y[order], axis=0)                                # (n, m, K) : sommes à gauche
    n_left = np.arange(1, n)[:, None]
    score = (S[:-1] ** 2).sum(2) / n_left + ((S[-1] - S[:-1]) ** 2).sum(2) / (n - n_left)
    score = np.where(xs[:-1] < xs[1:], score, -np.inf)            # coupure entre deux valeurs distinctes
    k, j = np.unravel_index(np.argmax(score), score.shape)
    if score[k, j] <= (S[-1, 0] ** 2).sum() / n * (1 + 1e-9):     # la variance ne baisse pas
        return None
    return feats[j], (xs[k, j] + xs[k + 1, j]) / 2


class _WeightedForest:
    """Forêt de régression à cibles vectorielles (bootstrap, CART, √d variables candidates par
    nœud), dont les variables candidates sont tirées, à chaque nœud, avec des probabilités
    proportionnelles à des poids (uniformes par défaut)."""

    def __init__(self, n_trees: int, seed):
        self.n_trees, self.rng = n_trees, np.random.default_rng(seed)

    def fit(self, X: np.ndarray, Y: np.ndarray, weights=None) -> "_WeightedForest":
        n, d = X.shape
        p = np.ones(d) if weights is None else np.asarray(weights, dtype=float)
        p = p / p.sum()
        m = min(max(1, int(np.sqrt(d))), np.count_nonzero(p))
        self.trees = [self._grow(X, Y, self.rng.integers(0, n, n), p, m) for _ in range(self.n_trees)]
        return self

    def _grow(self, X, Y, idx, p, m):
        """Un arbre, rangé en tableaux (variable, seuil, fils gauche, fils droit, valeur)."""
        feat, thr, left, right, value = [], [], [], [], []

        def node(idx) -> int:
            i = len(value)                                 # une feuille, tant qu'on ne coupe pas
            value.append(Y[idx].mean(axis=0))
            feat.append(-1)
            thr.append(0.0)
            left.append(-1)
            right.append(-1)
            split = _best_split(X[idx], Y[idx], self.rng.choice(len(p), m, replace=False, p=p))
            if split is not None:
                feat[i], thr[i] = split
                go = X[idx, feat[i]] <= thr[i]
                left[i], right[i] = node(idx[go]), node(idx[~go])
            return i

        node(idx)
        return tuple(map(np.array, (feat, thr, left, right, value)))

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.mean([_route(tree, X) for tree in self.trees], axis=0)


# ---------------------------------------------------------------- les méthodes

def _onehot(y: np.ndarray, K: int) -> np.ndarray:
    return np.eye(K)[y]


def _proba(P: np.ndarray) -> np.ndarray:
    """Ramène des scores à des probabilités : positives, chaque ligne somme à 1."""
    P = np.clip(P, 1e-12, None)
    return P / P.sum(axis=1, keepdims=True)


class TLSRF(Method):
    """Forêt source + forêt de correction des résidus (Li et Paul, 2025, algorithme 4)."""
    name = "TLSRF"
    uses_budget = True

    def fit(self, ctx: Context) -> "TLSRF":
        self._src, self._K = ctx.rf_src, ctx.K
        R = _onehot(ctx.yl, ctx.K) - full_proba(ctx.rf_src, ctx.Xl, ctx.K)    # résidus
        fit_part, dcov_part = np.array_split(np.random.default_rng(ctx.seed).permutation(len(R)), 2)
        w = dcov_weights(ctx.Xl[dcov_part], R[dcov_part])
        self._correction = None if w.sum() == 0 else (    # aucun signal : pas de correction
            _WeightedForest(ctx.n_trees, ctx.seed).fit(ctx.Xl[fit_part], R[fit_part], w))
        return self

    def predict_proba(self, X):
        P = full_proba(self._src, X, self._K)
        return P if self._correction is None else _proba(P + self._correction.predict(X))


class TransRF(Method):
    """Quatre forêts cibles combinées par régression linéaire (Gu, Han et Duan, 2023)."""
    name = "TransRF"
    uses_budget = True
    P_VAL, MIN_VAL = 0.1, 5        # validation : 10 % des exemples (TransRF.R), au moins 5

    def fit(self, ctx: Context) -> "TransRF":
        self._src, self._K = ctx.rf_src, ctx.K
        perm = np.random.default_rng(ctx.seed).permutation(len(ctx.yl))
        n_val = max(round(self.P_VAL * len(perm)), self.MIN_VAL)
        val, train = perm[:n_val], perm[n_val:]
        X, Y = ctx.Xl[train], _onehot(ctx.yl[train], ctx.K)
        PS, d = full_proba(ctx.rf_src, X, ctx.K), X.shape[1]
        forest = lambda i: _WeightedForest(ctx.n_trees, [ctx.seed, i])
        self._models = [
            forest(0).fit(X, Y),                                    # 0 : cible seule
            forest(1).fit(X, Y, ctx.rf_src.feature_importances_),   # 1 : importances source
            forest(2).fit(X, Y - PS),                               # 2 : résidus (p_S + δ)
            forest(3).fit(np.hstack([X, PS]), Y,                    # 3 : p_S comme variable,
                          np.r_[np.ones(d), np.full(ctx.K, 2.0)]),  #     de poids 2
        ]
        # régression linéaire avec constante, sans contrainte : lm(y.val ~ y0 + y1 + y2 + y3)
        A = self._predictions(ctx.Xl[val]).reshape(-1, 4)
        self._w = np.linalg.lstsq(np.column_stack([np.ones(len(A)), A]),
                                  _onehot(ctx.yl[val], ctx.K).ravel(), rcond=None)[0]
        return self

    def _predictions(self, X: np.ndarray) -> np.ndarray:
        """Les prédictions des quatre modèles, (n, K, 4)."""
        PS = full_proba(self._src, X, self._K)
        m0, m1, m2, m3 = self._models
        return np.stack([m0.predict(X), m1.predict(X), PS + m2.predict(X),
                         m3.predict(np.hstack([X, PS]))], axis=-1)

    def predict_proba(self, X):
        return _proba(self._w[0] + self._predictions(X) @ self._w[1:])
