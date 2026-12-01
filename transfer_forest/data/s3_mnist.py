"""Scénario S3 : MNIST, basse résolution vers résolution normale (Segev et al., 2017).

Images 28x28 en niveaux de gris (784 variables normalisées dans [0, 1]), 10 classes (chiffres 0..9).
20 000 images sont tirées de manière stratifiée et disjointe parmi les 70 000 images de MNIST :
    source : 10 000 images en basse résolution (blocs disjoints 4x4 moyennés, soit 7x7 super-pixels) ;
    cible  : 10 000 images à la résolution d'origine (28x28).

Données : fichiers IDX binaires (train-images, train-labels, t10k-images, t10k-labels) dans data/mnist/
(ignorés par git).
"""
import struct
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from transfer_forest.contracts import Scenario, check_scenario

DATA_DIR = Path(__file__).parents[2] / "data" / "mnist"
N_SOURCE = 10_000
N_TARGET = 10_000
DATA_SEED = 42
BLOCK_SIZE = 4                                    # 28x28 -> 7x7 super-pixels -> 28x28

CLASSES = tuple(str(k) for k in range(10))
FEATURES = tuple(f"p{i}" for i in range(28 * 28))


def _resolve_idx(stem: str, ext: str) -> Path:
    """Trouve le fichier IDX qu'il soit nommé avec un point ou un tiret."""
    for name in (f"{stem}.{ext}", f"{stem}-{ext}"):
        p = DATA_DIR / name
        if p.is_file():
            return p
    raise FileNotFoundError(f"Fichier MNIST introuvable dans {DATA_DIR} : {stem}.{ext}")


def _read_idx_images(path: Path) -> np.ndarray:
    """Lit un fichier IDX3 d'images MNIST et renvoie un tableau float64 (n, 28, 28) dans [0, 1]."""
    with path.open("rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        if magic != 2051:
            raise ValueError(f"En-tête IDX3 invalide ({magic}) dans {path}")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    return buf.reshape(n, rows, cols).astype(np.float64) / 255.0


def _read_idx_labels(path: Path) -> np.ndarray:
    """Lit un fichier IDX1 d'étiquettes MNIST et renvoie un tableau int64 (n,)."""
    with path.open("rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        if magic != 2049:
            raise ValueError(f"En-tête IDX1 invalide ({magic}) dans {path}")
        buf = np.frombuffer(f.read(), dtype=np.uint8)
    return buf.reshape(n).astype(np.int64)


def read_mnist() -> tuple[np.ndarray, np.ndarray]:
    """Charge l'ensemble des 70 000 images (28x28 dans [0, 1]) et étiquettes MNIST."""
    X_train = _read_idx_images(_resolve_idx("train-images", "idx3-ubyte"))
    y_train = _read_idx_labels(_resolve_idx("train-labels", "idx1-ubyte"))
    X_test = _read_idx_images(_resolve_idx("t10k-images", "idx3-ubyte"))
    y_test = _read_idx_labels(_resolve_idx("t10k-labels", "idx1-ubyte"))
    return np.concatenate([X_train, X_test], axis=0), np.concatenate([y_train, y_test], axis=0)


def downsample_blocks(images: np.ndarray, block_size: int = BLOCK_SIZE) -> np.ndarray:
    """Simule un capteur basse résolution : moyenne par blocs disjoints block_size x block_size."""
    n, h, w = images.shape
    if h % block_size or w % block_size:
        raise ValueError(f"Dimensions ({h}, {w}) non divisibles par {block_size}")
    pooled = images.reshape(n, h // block_size, block_size, w // block_size, block_size).mean(axis=(2, 4))
    return np.repeat(np.repeat(pooled, block_size, axis=1), block_size, axis=2)


def load_s3() -> list[Scenario]:
    X_all, y_all = read_mnist()
    idx_all = np.arange(len(y_all))
    idx_sub, _ = train_test_split(idx_all, train_size=N_SOURCE + N_TARGET,
                                  stratify=y_all, random_state=DATA_SEED)
    idx_s, idx_t = train_test_split(idx_sub, train_size=N_SOURCE,
                                    stratify=y_all[idx_sub], random_state=DATA_SEED)

    Xs_img = downsample_blocks(X_all[idx_s], BLOCK_SIZE)
    Xt_img = X_all[idx_t]

    scn = Scenario(
        name="S3",
        family="S3",
        Xs=Xs_img.reshape(N_SOURCE, -1),
        ys=y_all[idx_s].astype(np.int64),
        Xt=Xt_img.reshape(N_TARGET, -1),
        yt=y_all[idx_t].astype(np.int64),
        class_names=CLASSES,
        feature_names=FEATURES,
        metric="error",
        params={"block_size": BLOCK_SIZE, "data_seed": DATA_SEED},
    )
    check_scenario(scn)
    return [scn]
