# transfer-forest

Pipeline d'expériences autour de l'apprentissage par transfert pour les forêts aléatoires. Le package `transfer_forest` regroupe les scénarios de données (`S0` à `S6`), les 13 méthodes comparées (références et méthodes de transfert), le découpage emboîté, l'évaluation statistique et le moteur d'expériences.

> **Ce que contient le projet selon la façon dont on l'a reçu :**
>
> | | Code, tests, notebooks | Résultats des campagnes | Jeux de données (`data/`) |
> |---|---|---|---|
> | **Dépôt Git** (`git clone`) | oui | oui | oui, **sauf MNIST** (`S3`, à télécharger) |
> | **Archive `.zip`** | oui | oui | **non** (à télécharger, voir plus bas) |
>
> Les résultats sont donc toujours présents, et les notebooks conservent leurs sorties et graphiques déjà exécutés pour lecture directe. Sans les données, seul le scénario synthétique `S0` peut être relancé.

> **Ne pas écraser les résultats officiels.** Toutes les campagnes versionnées ont été lancées sur **une seule et même machine** (voir *Versions de référence*), afin que les temps et les poids des modèles soient comparables. Toute nouvelle campagne s'écrit dans un **nouveau dossier** avec `--out` (voir *Lancer l'expérience*) ; ne jamais relancer une campagne dans `results/`, `results_complements/` ou `results_methodes_12_13/`.

---

## Prérequis et librairies requises

- **Python** : version **3.10 ou supérieure**.
- **Accès Internet** lors de l'installation (téléchargement des dépendances sur PyPI, dont `setuptools>=61`).
- **Git dans le `PATH`** : requis pour lancer le moteur `python -m transfer_forest.run` (`code_version()` interroge le binaire `git` pour enregistrer la version du code ; hors dépôt Git, il renvoie simplement `"inconnue"`, mais échoue si l'exécutable `git` est absent du système).

### Librairies Python utilisées

Déclarées dans `pyproject.toml` et installées automatiquement par `pip install -e .` :

| Catégorie | Librairies |
|---|---|
| Cœur (`pip install -e .`) | `numpy`, `pandas`, `scikit-learn`, `scipy`, `joblib`, `matplotlib` |
| Notebooks (`[notebooks]`) | `jupyter` (inclut `IPython` et `ipykernel`) |
| Tests (`[dev]`) | `pytest` |

### Versions de référence

Versions de la machine sur laquelle **toutes les campagnes versionnées** ont été produites. Une autre version de `scikit-learn` peut donner des forêts, donc des notes, légèrement différentes.

| Python | numpy | pandas | scikit-learn | scipy | joblib | matplotlib | pytest |
|---|---|---|---|---|---|---|---|
| 3.14.3 | 2.4.2 | 3.0.1 | 1.8.0 | 1.17.1 | 1.5.3 | 3.10.8 | 9.2.0 |

---

## Installation

### Option 1 : depuis l'archive `.zip`

Décompresser l'archive puis créer un environnement virtuel dédié à la racine du dossier `transfer-forest` :

**Linux / macOS :**

```bash
unzip transfer-forest.zip
cd transfer-forest
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[notebooks,dev]"
```

**Windows (PowerShell) :**

```powershell
Expand-Archive transfer-forest.zip -DestinationPath .
cd transfer-forest
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[notebooks,dev]"
```

- `pip install -e .` suffit pour exécuter uniquement le moteur en ligne de commande (sans Jupyter ni pytest).
- L'option `-e` installe le package en mode éditable : les modifications locales sont prises en compte sans réinstaller.

### Option 2 : depuis le dépôt Git (accès privé IMT Atlantique)

```bash
git clone https://gitlab.imt-atlantique.fr/c25trand/transfer-forest.git
cd transfer-forest
python -m venv .venv
# activer .venv comme ci-dessus, puis :
pip install -e ".[notebooks,dev]"
```

### Fabriquer l'archive `.zip` (sans les jeux de données)

Depuis un clone du dépôt, la commande suivante écrit l'archive à côté du dossier, à partir de `main`, sans `data/`, sans l'historique `.git` et sans les fichiers locaux (`.venv`, MNIST…). Elle ne modifie pas le dépôt.

```bash
git archive --format=zip --prefix=transfer-forest/ -o ../transfer-forest.zip main ':(exclude)data'
```

### Dans un notebook (Jupyter, VS Code, Google Colab)

**En local :** lancer Jupyter depuis la racine du projet (avec `.venv` activé), puis ouvrir un notebook dans `notebooks/` :

```bash
jupyter lab          # ou : jupyter notebook
```

> **Important :** les notebooks chargent les résultats via `Path("..") / "results"`. Le répertoire de travail du noyau doit donc être `notebooks/` (comportement par défaut de Jupyter et VS Code lorsqu'on ouvre un fichier de ce dossier). Dans VS Code, penser à sélectionner le noyau Python de `.venv`.

**Sur Google Colab (avec l'archive `.zip`) :** envoyer `transfer-forest.zip` dans Colab (icône de dossier à gauche, puis bouton d'envoi), puis dans la première cellule :

```python
!unzip -q transfer-forest.zip
%cd transfer-forest
!pip install -e ".[notebooks]"
```

Redémarrer la session après l'installation (*Exécution > Redémarrer la session*), puis relancer les cellules.

**Sur Google Colab (depuis le dépôt Git privé, avec jeton) :** sur GitLab (*avatar > Preferences > Access tokens*), créer un jeton avec la seule case `read_repository` (ou utiliser un *Deploy token* en lecture seule). Ne jamais enregistrer ce jeton dans une cellule ou un commit :

```python
from getpass import getpass
token = getpass("Jeton GitLab : ")
!git clone https://oauth2:{token}@gitlab.imt-atlantique.fr/c25trand/transfer-forest.git
%cd transfer-forest
!pip install -e ".[notebooks]"
```

---

## Téléchargement et préparation des jeux de données

**Depuis le dépôt Git**, tout est déjà en place sauf MNIST (`S3`) : seule la procédure *S3 — MNIST* ci-dessous est nécessaire. **Depuis l'archive `.zip`**, toutes les données sont à télécharger. Les chargeurs attendent leurs fichiers dans le dossier `data/` à la racine du projet, avec **des noms et formats précis** (compression `.gz` ou non, ligne d'en-tête pour S1).

### Vue d'ensemble

| Scénario | Jeu de données | Fichier(s) attendu(s) dans `data/` | Dans le dépôt Git | Préparation requise |
|---|---|---|---|---|
| `S0` | Synthétique (`S0a`–`S0f`) | *Aucun* (généré à la volée) | — | Aucune |
| `S1` | Letter (UCI 59) | `data/letter_recognition.csv` | oui | Renommer `letter-recognition.data` et **ajouter la ligne d'en-tête** |
| `S2` | Landmine (Duke) | `data/landmine/LandmineData.mat` | oui | Extraire `.mat` tel quel |
| `S3` | MNIST | `data/mnist/{train,t10k}-{images,labels}.idx{3,1}-ubyte` | **non** | **Décompresser** les 4 `.gz` (format IDX brut) |
| `S4` | Gas Sensor Array Drift (UCI 224) | `data/gas_sensor_drift/batch1.dat.gz` … `batch10.dat.gz` | oui | **Compresser en `.gz`** les 10 fichiers `batchN.dat` |
| `S5` | C-MAPSS (NASA) | `data/cmapss/train_FD001.txt.gz`, `train_FD002.txt.gz` | oui | **Compresser en `.gz`** les 2 fichiers `.txt` |
| `S6` | HHAR (UCI 344) | `data/hhar/windows.csv.gz` | oui | Décompresser l'archive brute (~3,3 Go) puis lancer `python -m transfer_forest.data.s6_hhar` |

### Procédures détaillées par scénario

#### S1 — Letter Recognition (UCI n° 59)
- **Source :** <https://archive.ics.uci.edu/dataset/59/letter+recognition>
- Télécharger l'archive UCI (`letter+recognition.zip`), en extraire `letter-recognition.data` (ce fichier brut n'a pas d'en-tête).
- Créer `data/letter_recognition.csv` en ajoutant la ligne d'en-tête exacte suivante en première ligne :
  ```text
  lettr,x-box,y-box,width,high,onpix,x-bar,y-bar,x2bar,y2bar,xybar,x2ybr,xy2br,x-ege,xegvy,y-ege,yegvx
  ```
- Exemple en Python (depuis la racine, avec `letter-recognition.data` téléchargé dans le dossier courant) :
  ```python
  from pathlib import Path
  header = "lettr,x-box,y-box,width,high,onpix,x-bar,y-bar,x2bar,y2bar,xybar,x2ybr,xy2br,x-ege,xegvy,y-ege,yegvx\n"
  Path("data").mkdir(exist_ok=True)
  Path("data/letter_recognition.csv").write_text(
      header + Path("letter-recognition.data").read_text(encoding="utf-8"), encoding="utf-8"
  )
  ```

#### S2 — Landmine (Xue et al., 2007 — Duke)
- **Source originale :** `http://people.ee.duke.edu/~lcarin/LandmineData.zip` *(lien historique souvent indisponible)*.
- **Miroirs publics GitHub :** par exemple [Hong-Ming/Model-Change-Detection](https://github.com/Hong-Ming/Model-Change-Detection) ou [paulruvolo/ELLA](https://github.com/paulruvolo/ELLA) (fichier `LandmineData.mat` contenant les tableaux de cellules `feature` et `label` pour les 29 champs).
- Placer le fichier sous `data/landmine/LandmineData.mat` (respecter la casse exacte).

#### S3 — MNIST
- **Miroirs publics fiables (format IDX original) :**
  - Miroir PyTorch / OSSCI : `https://ossci-datasets.s3.amazonaws.com/mnist/`
    - `train-images-idx3-ubyte.gz`
    - `train-labels-idx1-ubyte.gz`
    - `t10k-images-idx3-ubyte.gz`
    - `t10k-labels-idx1-ubyte.gz`
  - Miroir GitHub alternatif : `https://raw.githubusercontent.com/fgnt/mnist/master/` (mêmes 4 noms de fichiers `.gz`).
- **Important :** **décompresser** les 4 archives `.gz` et placer les 4 fichiers binaires IDX bruts (~55 Mo au total) dans `data/mnist/`. Le chargeur accepte indifféremment un tiret ou un point avant l'extension (`train-images-idx3-ubyte` ou `train-images.idx3-ubyte`, idem pour les 3 autres). Ces fichiers ne sont pas versionnés (`data/mnist/` est dans `.gitignore`).

#### S4 — Gas Sensor Array Drift (UCI n° 224)
- **Source :** <https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset> (DOI : `10.24432/C5RP6W`).
- Extraire les 10 fichiers `batch1.dat` à `batch10.dat` dans `data/gas_sensor_drift/`, puis les **compresser individuellement en `.gz`** (`batch1.dat.gz` à `batch10.dat.gz`) :
  ```bash
  gzip data/gas_sensor_drift/batch*.dat
  ```
  *(Sous Windows / sans `gzip`, en Python : `import gzip, shutil, pathlib; [shutil.copyfileobj(open(p,"rb"), gzip.open(str(p)+".gz","wb")) for p in pathlib.Path("data/gas_sensor_drift").glob("batch*.dat")]`.)*

#### S5 — C-MAPSS (NASA Turbofan Engine Degradation)
- **Source officielle :** [NASA Open Data Portal — CMAPSS](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) (archive directe `https://data.nasa.gov/docs/legacy/CMAPSSData.zip`) ou miroir [Zenodo](https://zenodo.org/records/15346912).
- Extraire `train_FD001.txt` et `train_FD002.txt` dans `data/cmapss/`, puis les **compresser en `.gz`** (`train_FD001.txt.gz` et `train_FD002.txt.gz`) :
  ```bash
  gzip data/cmapss/train_FD001.txt data/cmapss/train_FD002.txt
  ```

#### S6 — HHAR (UCI n° 344)
- **Source :** <https://archive.ics.uci.edu/dataset/344/heterogeneity+activity+recognition> (fichier `Activity recognition exp.zip`, ~3,3 Go une fois décompressé).
- Décompresser l'archive dans `data/hhar/` (elle contient `Phones_accelerometer.csv`, `Phones_gyroscope.csv`, `Watch_accelerometer.csv`, `Watch_gyroscope.csv`), puis construire le cache de fenêtres (`data/hhar/windows.csv.gz`, ~5 Mo, quelques minutes) :
  ```bash
  python -m transfer_forest.data.s6_hhar
  ```
  Une fois `data/hhar/windows.csv.gz` créé, les fichiers bruts (3,3 Go) et le sous-dossier `data/hhar/partials/` ne sont plus nécessaires pour lancer les expériences.

---

## Résultats des campagnes (versionnés)

Les 13 méthodes ont des résultats pour les 7 scénarios, tous produits sur la même machine (20 graines, 5 budgets, 50 arbres). Ils sont répartis dans trois dossiers, selon la campagne qui les a produits :

| Dossier | Scénarios | Méthodes |
|---|---|---|
| `results/` | `S1`, `S4`, `S5` | les 11 méthodes d'origine : `Src`, `Tgt`, `Union`, `Oracle`, `Union-P`, `Relab`, `SER`, `STRUT`, `MIX`, `SER*`, `STRUT*` |
| `results_methodes_12_13/` | `S0a`–`S0f`, `S1`, `S2`, `S4`, `S5`, `S6` | `TLSRF` et `TransRF`, avec `Src`, `Tgt`, `Union` pour les gains |
| `results_complements/` | `S0a`–`S0f`, `S2`, `S6` | les 11 méthodes d'origine |
| `results_complements/` | `S3` | les 13 méthodes |

Pour un scénario donné, il suffit donc de lire ses fichiers dans les deux dossiers concernés (par exemple, pour `S1` : `results/S1.csv` et `results_methodes_12_13/S1.csv`). Les références `Src`, `Tgt` et `Union` présentes dans les deux dossiers sont identiques (même découpage, mêmes graines).

---

## Lancer l'expérience

Depuis la racine du projet (avec l'environnement virtuel activé). **Toujours indiquer un nouveau dossier de sortie avec `--out`** : sans cette option, le moteur écrit dans `results/` et écraserait les résultats officiels.

```bash
python -m transfer_forest.run S0 --out results_essai                         # fonctionne sans dataset externe (~7 min sur 8 cœurs)
python -m transfer_forest.run S1 --out results_essai                         # ou S2, S3, S4, S5, S6 (après préparation des données)
python -m transfer_forest.run S1 S5 --out results_essai                      # plusieurs familles à la suite
python -m transfer_forest.run S1 --methods SER STRUT --out results_essai     # uniquement ces méthodes (+ Src, Tgt, Union)
python -m transfer_forest.run S6 --jobs 4 --out results_essai                # limiter le nombre de processus parallèles
```

Le moteur (`transfer_forest/run.py`) exécute le pipeline complet : découpage test / réserve, caractérisation du décalage, apprentissage et évaluation sur les 20 graines en parallèle (`--jobs -1` par défaut : tous les cœurs), puis calcul des gains, tests statistiques et figures. Il n'écrit que dans le dossier `--out` et ne fusionne jamais avec des fichiers existants.

> **Ordre de grandeur des ressources :** les campagnes complètes (13 méthodes × 20 graines) sur les grands scénarios (`S3` MNIST, `S5` C-MAPSS, `S6` HHAR) peuvent prendre plusieurs dizaines de minutes et consommer plusieurs Go de RAM en parallèle. Utiliser `--jobs 2` ou `--jobs 4` sur une machine à mémoire limitée. Les temps mesurés (`t_fit`, `t_predict`…) dépendent de la machine et du nombre de processus : ils ne se comparent qu'au sein d'une même campagne.

### Fichiers générés dans le dossier `--out`

| Fichier | Contenu |
|---|---|
| `<S>.csv` | Une ligne par `(graine, budget, méthode)` : notes, temps d'apprentissage/prédiction, poids, version du code (**1 140 lignes** pour les 13 méthodes : 2 méthodes sans budget + 11 méthodes × 5 budgets, sur 20 graines) |
| `<S>_summary.csv` | Synthèse par `(budget, méthode)` : gains `G_Tgt` et `G_ref`, IC à 95 %, taux de victoire, p-valeurs de Wilcoxon (brute et ajustée par Holm), économie d'annotation (`saving`), budget de croisement (`crossover_n_T`) |
| `<S>_shift.csv` | Caractérisation du décalage : AUC du classifieur de domaine (avec et sans variable de coupe), écart des proportions, écart de domaine |
| `<S>_timing.csv` | Coût moyen et écart-type par méthode : `t_fit`, `t_predict`, `t_predict_per_1000`, `size_bytes`, `t_load` |
| `<F>_timing.csv` | Pour une famille multi-scénarios (`S0`), même tableau de coût agrégé sur tous ses scénarios (`S0_timing.csv`) |
| `<S>_scores.png`, `<S>_gains.png` | Courbes de score selon le budget et courbes de gains avec intervalles de confiance à 95 % |

---

## Méthodologie, métriques et pipeline

### Le pipeline

| Étape | Module | Rôle |
|---|---|---|
| Contrat | `contracts.py` | Formats communs : `Scenario`, `Context`, `Method`, `make_forest` (50 arbres CART, `max_features="sqrt"`) |
| Scénarios | `data/` | `load_scenarios("S1")` (`S0` à `S6`) |
| Décalage | `shift.py` | `characterize(scn, reserve)` : AUC domaine, écart de proportions, écart de domaine |
| Tirages | `splits.py` | `split_target`, `budgets`, `reserve_order`, `draws` |
| Méthodes | `methods/` | `METHODS`, `make_method(name)` (13 méthodes) |
| Notation | `evaluation.py` | `evaluate(y_test, P, critical_class)` : `error`, `ber`, `f1_macro`, `fnr_critical`, `log_loss` |
| Analyse | `scoring.py`, `plots.py` | Gains `G_Tgt` / `G_ref`, bootstrap IC 95 %, Wilcoxon-Holm, synthèse et graphiques |
| Moteur | `run.py` | Exécution complète d'une ou plusieurs familles de scénarios |

### Les 13 méthodes disponibles (`METHODS`)

- **Références sans transfert :** `Src` (forêt source seule), `Tgt` (forêt cible seule sur le budget `n_T`), `Union` (concaténation source + cible), `Oracle` (forêt cible entraînée sur toute la réserve cible).
- **Transfert par repondération :** `Union-P` (source + cible surpondérée pour équilibrer le poids des deux domaines).
- **Adaptation de la forêt source (Segev et al., 2017 ; Minvielle et al., 2019 — `methods/segev.py`) :** `Relab` (réétiquetage des feuilles), `SER` (expansion + élagage), `STRUT` (déplacement des seuils par gain de divergence de Jensen-Shannon), `MIX` (moyenne SER + STRUT), `SER*` (SER protégeant les feuilles de classe rare), `STRUT*` (STRUT avec correction des a priori).
- **Correction de la forêt source sans la modifier (`methods/correction.py`) :** `TLSRF` (Li et Paul, 2025 : forêt de correction des résidus, variables tirées selon leur covariance de distance) et `TransRF` (Gu, Han et Duan, 2023 : quatre forêts cibles combinées par régression linéaire, traduction de leur code R).

### Métriques et indicateurs de synthèse

- **Note principale (`Scenario.metric`) :** `error` (taux d'erreur, pour `S0`, `S1`, `S3`, `S6`) ou `ber` (*Balanced Error Rate*, moyenne des erreurs par classe, pour les jeux déséquilibrés `S2`, `S4`, `S5`). Plus bas = meilleur.
- **Notes secondaires :** `f1_macro`, `fnr_critical` (taux de faux négatifs de la classe critique ou de la pire classe), `log_loss`.
- **Gains (positif = la méthode améliore la référence) :**
  - `G_Tgt = score(Tgt) - score(méthode)` ;
  - `G_ref = min(Src, Tgt, Union) - score(méthode)`. `Union-P` est évaluée comme une méthode de transfert et reçoit donc ses propres gains `G_Tgt` et `G_ref`.
- **Tests et synthèse :** intervalles de confiance à 95 % par bootstrap sur les 20 graines, test de Wilcoxon apparié corrigé par Holm sur les 5 budgets, **économie d'annotation** (`saving` : rapport entre le budget dont `Tgt` aurait besoin pour atteindre le même score et `n_T`) et **budget de croisement** (`crossover_n_T` : plus petit budget à partir duquel le gain sur `Tgt` n'est plus significatif).

---

## Notebooks d'expériences

Les notebooks dans `notebooks/` contiennent déjà leurs sorties et graphiques exécutés (lisibles directement). Ils lisent leurs fichiers dans `../results/` ; or les résultats officiels de `S0`, `S2`, `S3`, `S6` et ceux de `TLSRF` et `TransRF` sont dans `results_complements/` et `results_methodes_12_13/` (voir *Résultats des campagnes*). Pour **réexécuter** un notebook, faire pointer sa variable `RESULTS` vers le bon dossier, ou vers le dossier `--out` d'une nouvelle campagne.

- `demo_s1.ipynb` : démonstration complète sur `S1` (Letter), du décalage aux conclusions (lit `results/S1.csv`).
- `experience_s0.ipynb` : banc d'essai synthétique `S0`, frontières apprises selon les six décalages (lit `S0a.csv`…`S0f.csv` et `S0a_timing.csv`…`S0f_timing.csv`).
- `experience_s3.ipynb` : expérience complète sur `S3` MNIST (lit `S3.csv`).
- `experience_s4.ipynb` : expérience complète sur `S4` Gas Sensor Array Drift (lit `results/S4.csv`).
- `exploration_donnees_s4.ipynb` : exploration des données de `S4`, lot par lot (lit `data/gas_sensor_drift/batch*.dat.gz`).
- `experience_s5.ipynb` : expérience complète sur `S5` C-MAPSS (lit `results/S5.csv`).
- `experience_s6.ipynb` : expérience complète sur `S6` HHAR (lit `S6.csv` et `S6_timing.csv`).
- `experience_references_s1.ipynb` : calcul direct des références sans transfert sur `S1` (ne lit pas `results/`).
- `experience_transfert_s1.ipynb` : exécution incrémentale des méthodes sur `S1`, enregistrée dans `results/s1_transfert.csv`.

*(Remarque : le scénario `S2` Landmine dispose d'un chargeur et de tests unitaires, mais pas de notebook d'analyse dédié.)*

---

## Structure du projet

```text
transfer-forest/
├── data/                     # jeux de données des scénarios S1 à S6 (MNIST à ajouter ; absent de l'archive .zip)
├── notebooks/                # notebooks d'expériences et d'exploration (sorties précalculées incluses)
├── results/                  # campagne d'origine : S1, S4, S5, 11 méthodes
├── results_complements/      # S0, S2, S6 (11 méthodes) et S3 (13 méthodes)
├── results_methodes_12_13/   # TLSRF et TransRF (avec Src, Tgt, Union) sur S0, S1, S2, S4, S5, S6
├── tests/                    # tests unitaires (pytest)
├── transfer_forest/          # le package Python (contrats, data/, methods/, moteur, évaluation, figures)
├── conftest.py               # configuration pytest
├── pyproject.toml            # métadonnées et dépendances du package
└── README.md                 # cette documentation
```

---

## Détail des scénarios

### Scénario S0 : banc d'essai synthétique (`transfer_forest/data/s0_synthetic.py`)

Des points tirés uniformément dans $[0, 1]^2$, deux classes : `dedans` si le point tombe dans une zone, `dehors` sinon. La zone de référence est un rectangle centré de 0,5 × 0,3 (15 % de points dedans), un rectangle plutôt qu'un disque pour que la rotation compte. La source (2 000 points) utilise cette zone ; la cible (2 000 points) subit l'un des six décalages. Le concept étant connu, on peut tracer les frontières apprises par chaque méthode.

| Scénario | Décalage | Intensité par défaut |
|---|---|---|
| `S0a` | translation : la zone glisse vers la droite | d = 0,25 |
| `S0b` | division : la zone est coupée en deux moitiés écartées | écart de 0,25 |
| `S0c` | dilatation : la zone est agrandie | côtés × 1,5 |
| `S0d` | rotation : la zone tourne autour de son centre | θ = 45° |
| `S0e` | proportions : même zone, plus de points dedans | 15 % → 50 % |
| `S0f` | sélection : même zone, 70 % des points cibles tirés près d'un coin de la zone | f = 0,7 |

- **Une famille, six scénarios** : `load_scenarios("S0")` les renvoie tous (`family="S0"`), et le moteur écrit `S0a.csv`, `S0a_summary.csv`, etc., ainsi que `S0_timing.csv` (coût agrégé sur les six scénarios).
- **Autre intensité** : `make_s0("d", 30)` fabrique la rotation de 30° (`S0d_30`). L'intensité 0 redonne la source.
- **Budgets** : `n_T` va de 20 à 400 exemples (réserve cible de 1 000).
- **Données** : aucune, tout est généré (graine fixe `SEED = 0`).

### Scénario S1 : Letter (`transfer_forest/data/s1_letter.py`)

Reconnaissance de 26 lettres capitales (UCI n° 59), 20 000 exemples décrits par 16 variables entières ; note : taux d'erreur (`error`). Découpage reproduisant Segev et al. (2017) sur la variable `x2bar` (variance horizontale des pixels allumés) :

- **Source** : `x2bar <= médiane`, lettres étroites (10 822 exemples).
- **Cible** : `x2bar > médiane`, lettres étalées (9 178 exemples). Budgets : 108, 216, 541, 1 082, 2 164.
- **Données** : `data/letter_recognition.csv` (voir section *Téléchargement et préparation des jeux de données*).

### Scénario S2 : Landmine (`transfer_forest/data/s2_landmine.py`)

Détection de mines (Duke, Xue et al., 2007) : 29 champs, 9 variables par objet détecté, classe `mine` (environ 6 %) ou `leurre`. Note principale : `ber` ; `fnr_critical` est la part des mines ratées.

- **Source** : champs 1 à 15, fortement végétalisés.
- **Cible** : champs 16 à 29, terrain nu ou désert. Pas de `groups_t` : le test est tiré au hasard et stratifié dans la cible, comme chez Segev et al.
- **Données** : `data/landmine/LandmineData.mat`.

### Scénario S3 : MNIST (`transfer_forest/data/s3_mnist.py`)

Chiffres manuscrits de 28 × 28 pixels (784 variables), 10 classes ; note : taux d'erreur (`error`). Comme Segev et al., la source simule un capteur basse résolution.

- **Source** : 10 000 images en basse résolution (blocs de 4 × 4 pixels moyennés).
- **Cible** : 10 000 autres images, à la résolution d'origine.
- **Données** : quatre fichiers IDX **décompressés** dans `data/mnist/`, non versionnés ; sans eux, `load_s3()` échoue ainsi que les tests de `tests/test_s3_mnist.py`.

### Scénario S4 : Gas Sensor Array Drift (`transfer_forest/data/s4_sensor.py`)

16 capteurs chimiques (128 variables) reconnaissent 6 gaz ; mesures étalées sur 36 mois (UCI n° 224). La réponse des capteurs dérive avec le temps ; note : `ber`.

- **Source** : lots 1 et 2, les 10 premiers mois (1 689 mesures).
- **Cible** : lots 3 à 10, mois 11 à 36 (12 221 mesures). Budgets : 17 à 338 mesures étiquetées.
- **Données** : `data/gas_sensor_drift/batch1.dat.gz` à `batch10.dat.gz` (format svmlight compressé gzip).

### Scénario S5 : C-MAPSS (`transfer_forest/data/s5_cmapss.py`)

Turboréacteurs simulés par la NASA, suivis cycle après cycle jusqu'à la panne. Un exemple est un cycle d'un moteur : 3 réglages de vol et 21 capteurs. Tâche : prédire une **panne dans les 30 cycles** (classe `panne`, 15 % des cycles), notée en `ber` ; `fnr_critical` est la part des pannes ratées.

- **Source** : FD001, 100 moteurs, un seul régime de vol (20 631 cycles).
- **Cible** : FD002, 260 moteurs, six régimes de vol (53 759 cycles). Même panne (usure du compresseur haute pression) ; ce sont les conditions de vol qui changent les mesures. Un seul des six régimes (15 % des cycles) correspond à la source.
- **`groups_t`** : le moteur de chaque cycle cible (chaque moteur va entier dans le test ou dans la réserve : 130 moteurs chacun).
- **Données** : `data/cmapss/train_FD001.txt.gz` et `train_FD002.txt.gz`.

### Scénario S6 : HHAR (`transfer_forest/data/s6_hhar.py`)

Reconnaissance d'activité (6 classes : `bike`, `sit`, `stairsdown`, `stairsup`, `stand`, `walk`) à partir de l'accéléromètre et du gyroscope de téléphones et de montres (UCI n° 344, 9 utilisateurs). Les appareils ne se portent pas au même endroit et n'échantillonnent pas à la même fréquence (50 à 200 Hz) : le décalage entre domaines est réel (AUC du classifieur de domaine ≈ 1, la forêt source se trompe à 61 % sur la cible). Note : `error`.

- **Fenêtres** : fenêtres de 2 s sans recouvrement, par appareil et utilisateur ; 32 variables = 2 capteurs × 4 signaux (x, y, z, norme) × 4 résumés (moyenne, écart-type, min, max). Les fenêtres `null`, impures (< 90 % d'une même étiquette), trop courtes (< 40 échantillons par capteur) et les `samsungold` (sans gyroscope) sont écartés.
- **Source et cible** : montres → téléphones (7 521 → 35 175 fenêtres). Le sens inverse dépasse la réserve au budget 20 %, mais reste accessible hors protocole via `make_scenario(windows, source="phone", target="watch")`.
- **`groups_t`** : l'utilisateur de chaque fenêtre cible (5 utilisateurs dans le test, 4 dans la réserve).
- **Données** : `data/hhar/windows.csv.gz` (généré par `python -m transfer_forest.data.s6_hhar` à partir de l'archive brute UCI 344).

---

## Découpage des données (`transfer_forest/splits.py`)

```text
cible ──┬── test    (scn.test_frac = 50 %, stratifié ou par groupes, toujours le même)
        └── réserve
               └── pour chaque graine : un ordre de la réserve
                     ├── les n_T premiers : exemples cibles annotés du budget
                     └── le reste : non annoté
```

- **Test** : tiré une fois pour toutes (graine fixe `TEST_SEED = 12345`), stratifié sur les classes ; si `groups_t` est renseigné (`S5`, `S6`), chaque groupe va entier dans le test ou dans la réserve.
- **Budgets** : `n_T = round(p * n_S)` pour `p ∈ BUDGETS = (0.01, 0.02, 0.05, 0.10, 0.20)`, borné inférieurement par `K` (au moins un exemple par classe).
- **Tirages emboîtés** : pour chacune des 20 graines (`SEEDS = range(20)`), les `K` premiers éléments de la réserve couvrent les `K` classes, puis chaque budget prend les `n_T` premiers : $D_T(1\,\%) \subset D_T(2\,\%) \subset \dots$

```python
from transfer_forest.splits import BUDGETS, SEEDS, budgets, reserve_order, split_target

reserve, test = split_target(scn)              # une fois par scénario
n_T = budgets(scn, len(reserve))               # {p: n_T}
for seed in SEEDS:
    order = reserve_order(scn.yt[reserve], seed)
    for p in BUDGETS:
        lab = reserve[order[:n_T[p]]]          # exemples cibles annotés
        unl = reserve[order[n_T[p]:]]          # reste de la réserve, sans étiquettes
```

---

## Ajouter une méthode

Écrire la classe héritant de `Method` dans `transfer_forest/methods/`, puis l'enregistrer dans le dictionnaire `METHODS` de `transfer_forest/methods/__init__.py`. Elle devient alors disponible via `make_method(name)` et l'option `--methods` de `run.py`.

---

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests -q
```

**Depuis le dépôt Git**, tous les tests passent une fois MNIST placé dans `data/mnist/` ; sans lui, seuls ceux de `tests/test_s3_mnist.py` échouent.

**Depuis l'archive `.zip` (sans les données) :** les tests qui chargent les fichiers de `data/` (`test_s2_landmine.py`, `test_s3_mnist.py`, `test_s4_sensor.py`, `test_s5_cmapss.py`, et le test de chargement du cache de `test_s6_hhar.py`) échoueront tant que les données ne sont pas téléchargées. Pour vérifier immédiatement toute la logique du package (découpage, métriques, stats, méthodes de transfert, moteur, scénario `S0`) :

```bash
python -m pytest tests/test_splits.py tests/test_evaluation.py tests/test_stats.py tests/test_segev.py tests/test_correction.py tests/test_s0_synthetic.py tests/test_run.py -q
```

Ou pour ignorer uniquement un scénario dont les données manquent (par exemple `S3`) :

```bash
python -m pytest tests --ignore=tests/test_s3_mnist.py -q
```

---

## Problèmes fréquents

**`FileNotFoundError` sur `data/...` lors du chargement d'un scénario**
Les données manquent (MNIST n'est jamais versionné ; l'archive `.zip` ne contient aucun jeu de données). Vérifier dans la section *Téléchargement et préparation des jeux de données* :
- le chemin et la casse exacte du fichier ;
- la présence de la ligne d'en-tête pour `data/letter_recognition.csv` (`S1`) ;
- que les fichiers MNIST (`S3`) sont bien **décompressés** (pas `.gz`) ;
- que les fichiers de `S4` (`.dat.gz`) et `S5` (`.txt.gz`) sont bien **compressés en gzip**.

**`FileNotFoundError` sur `../results/S*.csv` en réexécutant un notebook**
Les résultats de ce scénario sont dans `results_complements/` ou `results_methodes_12_13/` (voir *Résultats des campagnes*). Faire pointer la variable `RESULTS` du notebook vers le bon dossier, et vérifier que le notebook est ouvert avec `notebooks/` comme répertoire de travail.

**`FileNotFoundError` concernant `git` lors de `python -m transfer_forest.run`**
`transfer_forest/run.py` appelle l'exécutable `git` pour renseigner la colonne `code_version`. Installer Git (<https://git-scm.com/>) et vérifier qu'il est accessible dans le `PATH` (`git --version`).

**`ModuleNotFoundError: No module named 'transfer_forest'`**
Le package n'est pas installé dans l'environnement Python actif. Vérifier avec `pip show transfer_forest`, puis relancer `pip install -e .` depuis la racine du projet. Dans un notebook, redémarrer le noyau après l'installation.

**`fatal: could not read Username for 'https://gitlab...'`** (dans Colab)
Le dépôt GitLab est privé et le clone s'est fait sans jeton. Utiliser l'archive `.zip` ou la procédure de jeton d'accès décrite dans *Dans un notebook*.
