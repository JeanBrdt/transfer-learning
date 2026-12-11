# transfer-forest

Pipeline d'expériences autour du transfert pour les forêts aléatoires. Le package `transfer_forest` contient les scénarios de données, les méthodes comparées et les contrats communs (contexte, construction des forêts).

## Installation

```bash
git clone https://gitlab.imt-atlantique.fr/c25trand/transfer-forest.git
cd transfer-forest
pip install -e .
```

L'option `-e` installe le package en mode éditable : les modifications du code sont prises en compte sans réinstaller.

Python 3.10 ou plus est requis. Pour faire tourner les notebooks (graphiques, Jupyter) ou les tests, ajouter les options correspondantes :

```bash
pip install -e ".[notebooks]"   # jupyter
pip install -e ".[dev]"         # pytest
```

### Dans un notebook (Colab, Jupyter)

Le package n'est pas sur PyPI, il faut donc l'installer dans l'environnement du notebook avant le moindre import. Le dépôt est **privé** : `git clone` a besoin d'un jeton d'accès en lecture, qu'on ne peut pas saisir dans Colab.

**Une fois par personne : créer un jeton.** Sur GitLab : avatar > Preferences > Access tokens, créer un jeton avec la seule case `read_repository`, et le copier tout de suite (il ne s'affiche qu'une fois). Ou utiliser le jeton d'équipe (« Deploy token », lecture seule) communiqué par le propriétaire du dépôt.

**Première cellule du notebook :**

```python
from getpass import getpass
token = getpass("Jeton GitLab : ")   # le jeton se colle dans la case qui s'ouvre
!git clone https://oauth2:{token}@gitlab.imt-atlantique.fr/c25trand/transfer-forest.git
%cd transfer-forest
!pip install -e ".[notebooks]"
```

Ne jamais écrire le jeton dans une cellule, dans un fichier ni dans un commit, et ne pas partager un notebook qui le contient.

Sur Colab, redémarrer la session après l'installation (Exécution > Redémarrer la session), puis relancer les cellules.

**Sans GitLab (si le serveur n'est pas joignable hors du réseau de l'école).** Compresser le dossier `transfer-forest` en `transfer-forest.zip` sur son ordinateur, l'envoyer dans Colab (icône de dossier à gauche, puis bouton d'envoi), puis :

```python
!unzip -q transfer-forest.zip
%cd transfer-forest
!pip install -e ".[notebooks]"
```

## Lancer l'expérience

Depuis la racine du dépôt :

```bash
python -m transfer_forest.run S1        # ou S0, S2, S3, S4, S5, S6
```

Le moteur (`transfer_forest/run.py`) fait tout, de bout en bout : découpage test / réserve,
mesure du décalage, puis, pour chacune des 20 graines (en parallèle), la forêt source et
chaque méthode à chaque budget, notées sur le test ; enfin l'analyse et les figures.
Sorties dans `results/` :

| Fichier | Contenu |
|---|---|
| `S1.csv` | une ligne par (graine, budget, méthode) : notes, temps, version du code (940 lignes) |
| `S1_summary.csv` | par (budget, méthode) : gains G_Tgt et G_ref, IC à 95 %, taux de victoire, Wilcoxon (p brute et Holm), économie d'annotation, budget de croisement |
| `S1_shift.csv` | le décalage : AUC du classifieur de domaine (avec et sans la variable de coupe), écart des proportions, écart de domaine |
| `S1_scores.png`, `S1_gains.png` | note selon le budget ; gains avec leurs IC |

G_ref compare à la meilleure des références Src, Tgt et Union, comme le prévoit le
protocole. Union-P (source + cible surpondérée) est jugée comme une méthode de transfert,
ce qu'elle est : elle a ses propres gains G_Tgt et G_ref.

## Le pipeline

| Étape | Module | Ce qu'il fournit |
|---|---|---|
| contrat | `contracts.py` | formats communs : `Scenario`, `Context`, `Method`, `make_forest` |
| scénarios | `data/` | `load_scenarios("S1")` |
| décalage | `shift.py` | `characterize(scn, reserve)` |
| tirages | `splits.py` | `split_target`, `draws` (voir plus bas) |
| méthodes | `methods/` | `METHODS`, `make_method(name)` |
| notation | `evaluation.py` | `evaluate(y_test, P)` : error, ber, f1_macro, fnr_critical, log_loss |
| analyse | `scoring.py`, `plots.py` | gains, Wilcoxon-Holm, synthèse, figures |
| moteur | `run.py` | l'expérience complète |

Les méthodes disponibles sont dans `METHODS` : les références sans transfert (`Src`, `Tgt`,
`Union`, `Oracle`), le transfert par repondération `Union-P`, les méthodes de Segev et al.
(`Relab`, `SER`, `STRUT`, `MIX`, `SER*`, `STRUT*`) et les méthodes qui corrigent la forêt source
sans la modifier (`methods/correction.py`) : `TLSRF` (Li et Paul, 2025 : forêt de correction des
résidus, variables tirées selon leur covariance de distance) et `TransRF` (Gu, Han et Duan, 2023 :
quatre forêts cibles combinées par régression linéaire, traduction de leur code R).

Scénarios disponibles : `S0` (banc d'essai synthétique, six scénarios `S0a` à `S0f`), `S1` (Letter), `S2` (Landmine), `S3` (MNIST), `S4` (Gas Sensor Array Drift), `S5` (C-MAPSS) et `S6` (HHAR).

Les notebooks d'expériences sont dans `notebooks/` :
- `demo_s1.ipynb` : la démonstration complète sur S1 (Letter), du décalage aux conclusions ;
- `experience_s0.ipynb` : le banc d'essai synthétique S0, les frontières apprises par chaque méthode selon le décalage ;
- `experience_s3.ipynb`, `experience_s4.ipynb`, `experience_s5.ipynb`, `experience_s6.ipynb` : un scénario chacun, du décalage au bilan ;
- `exploration_donnees_s4.ipynb` : l'exploration des données de S4, lot par lot ;
- `experience_references_s1.ipynb` : les références sans transfert sur S1 ;
- `experience_transfert_s1.ipynb` : toutes les méthodes de `METHODS` face aux références sur S1. Les résultats sont enregistrés dans `results/s1_transfert.csv` : en relançant, seules les combinaisons manquantes sont calculées.

## Structure du dépôt

```
transfer-forest/
├── data/             # données des scénarios
├── notebooks/        # notebooks d'expériences
├── results/          # résultats des campagnes, versionnés (S1, S4, S5)
├── results_methodes_12_13/   # campagne TLSRF et TransRF (avec Src, Tgt, Union)
├── tests/            # tests (pytest)
├── transfer_forest/  # le package
└── pyproject.toml
```

## Scénario S0 : banc d'essai synthétique (`transfer_forest/data/s0_synthetic.py`)

Des points tirés uniformément dans [0, 1]², deux classes : `dedans` si le point tombe dans une
zone, `dehors` sinon. La zone de référence est un rectangle centré de 0,5 × 0,3 (15 % de points
dedans), un rectangle plutôt qu'un disque pour que la rotation compte. La source (2 000 points)
utilise cette zone ; la cible (2 000 points) subit l'un des six décalages du protocole. Le concept
étant connu, on peut tracer les frontières apprises par chaque méthode.

```bash
python -m transfer_forest.run S0     # les six scénarios, environ 7 min sur 8 cœurs
```

| Scénario | Décalage | Intensité par défaut |
|---|---|---|
| `S0a` | translation : la zone glisse vers la droite | d = 0,25 |
| `S0b` | division : la zone est coupée en deux moitiés écartées | écart de 0,25 |
| `S0c` | dilatation : la zone est agrandie | côtés × 1,5 |
| `S0d` | rotation : la zone tourne autour de son centre | θ = 45° |
| `S0e` | proportions : même zone, plus de points dedans | 15 % → 50 % |
| `S0f` | sélection : même zone, 70 % des points cibles tirés près d'un coin de la zone | f = 0,7 |

- **Une famille, six scénarios** : `load_scenarios("S0")` les renvoie tous (`family="S0"`), et le
  moteur écrit `results/S0a.csv`, `S0a_summary.csv`, etc.
- **Coût sur toute la famille** : `results/S0_timing.csv`, mêmes colonnes que `S0a_timing.csv`,
  calculé sur les lignes des six scénarios réunies (toutes graines, tous budgets).
- **Autre intensité** : `make_s0("d", 30)` fabrique la rotation de 30° (scénario `S0d_30`).
  L'intensité 0 redonne la source. La zone source et la zone cible sont dans `scn.params`.
- **Budgets** : n_T va de 20 à 400 exemples, et la réserve de la cible (1 000) contient le plus gros.
- **Données** : aucune, tout est généré (graine fixe `SEED`).

## Scénario S2 : Landmine (`transfer_forest/data/s2_landmine.py`)

Détection de mines (Duke, Xue et al. 2007) : 29 champs, 9 variables par objet détecté,
classe `mine` (environ 6 %) ou `leurre`. Note principale : BER ; `fnr_critical` est la part des mines ratées.

- **Source** : champs 1 à 15, fortement végétalisés.
- **Cible** : champs 16 à 29, terrain nu ou désert. Pas de `groups_t` : le test est tiré au hasard
  et stratifié dans la cible, comme chez Segev et al.
- **Données** : `data/landmine/LandmineData.mat` (archive `LandmineData.zip` de Duke), versionné.

## Scénario S3 : MNIST (`transfer_forest/data/s3_mnist.py`)

Chiffres manuscrits de 28 × 28 pixels (784 variables), 10 classes ; note : taux d'erreur. Comme
Segev et al., la source simule un capteur basse résolution.

- **Source** : 10 000 images en basse résolution (blocs de 4 × 4 pixels moyennés).
- **Cible** : 10 000 autres images, à la résolution d'origine.
- **Données** : non versionnées. Placer les quatre fichiers IDX de MNIST (`train-images`,
  `train-labels`, `t10k-images`, `t10k-labels`) dans `data/mnist/` ; sans eux, le scénario ne se
  charge pas et ses deux tests échouent.

## Scénario S4 : Gas Sensor Array Drift (`transfer_forest/data/s4_sensor.py`)

16 capteurs chimiques (128 variables) reconnaissent 6 gaz ; mesures étalées sur 36 mois (UCI
n° 224). La réponse des capteurs dérive avec le temps ; note : BER.

- **Source** : lots 1 et 2, les 10 premiers mois (1 689 mesures).
- **Cible** : lots 3 à 10, mois 11 à 36 (12 221 mesures). Budgets : 17 à 338 mesures étiquetées.
- **Données** : `data/gas_sensor_drift/batch1.dat.gz` à `batch10.dat.gz` (format svmlight,
  compressés), lus directement par scikit-learn.

## Scénario S5 : C-MAPSS (`transfer_forest/data/s5_cmapss.py`)

Turboréacteurs simulés par la NASA, suivis cycle après cycle jusqu'à la panne. Un exemple est un
cycle d'un moteur : 3 réglages de vol et 21 capteurs. Tâche : prédire une **panne dans les
30 cycles** (classe `panne`, 15 % des cycles), notée en BER ; `fnr_critical` est la part des
pannes ratées.

- **Source** : FD001, 100 moteurs, un seul régime de vol (20 631 cycles).
- **Cible** : FD002, 260 moteurs, six régimes de vol (53 759 cycles). Même panne (usure du
  compresseur haute pression) ; ce sont les conditions de vol qui changent les mesures. Un seul
  des six régimes, 15 % des cycles, est celui de la source.
- **`groups_t`** : le moteur de chaque cycle cible. Le découpage met chaque moteur entier dans
  le test ou dans la réserve (130 moteurs chacun).
- **Données** : `data/cmapss/train_FD001.txt.gz` et `train_FD002.txt.gz`, tirés de l'archive
  CMAPSSData du NASA Prognostics Data Repository (« Turbofan Engine Degradation Simulation »).

## Scénario S6 : HHAR (`transfer_forest/data/s6_hhar.py`)

Reconnaissance d'activité (6 classes : bike, sit, stairsdown, stairsup, stand, walk) à partir de
l'accéléromètre et du gyroscope de téléphones et de montres (UCI n° 344, 9 utilisateurs). Les
appareils ne se portent pas au même endroit et n'échantillonnent pas à la même fréquence
(50 à 200 Hz) : le décalage entre domaines est réel (AUC du classifieur de domaine ≈ 1, la forêt
source se trompe à 61 % sur la cible).

```bash
python -m transfer_forest.run S6
```

- **Fenêtres** : les mesures brutes sont résumées en fenêtres de 2 s sans recouvrement, par
  appareil et par utilisateur. 32 variables = 2 capteurs × 4 signaux (x, y, z, norme) × 4 résumés
  (moyenne, écart-type, min, max). On écarte les fenêtres sans activité (`null`), celles où l'activité
  change (moins de 90 % d'une même étiquette) et celles de moins de 40 échantillons par capteur.
  Les `samsungold` n'ont pas de gyroscope et sont écartés.
- **Source et cible** : montres → téléphones (7 521 → 35 175 fenêtres). Le sens inverse est
  impossible avec le protocole : le budget maximal (20 % de la source = 7 035) dépasserait la
  réserve de la cible (3 760). `make_scenario(windows, source="phone", target="watch")` le permet
  tout de même pour des essais hors protocole.
- **`groups_t`** : l'utilisateur de chaque fenêtre de la cible. Le découpage met chaque utilisateur
  entier dans le test ou dans la réserve (5 utilisateurs et 19 984 fenêtres dans le test, 4 et
  15 191 dans la réserve) : aucune méthode n'est notée sur la personne qu'elle a vue.
- **Données** : le résumé en fenêtres est dans `data/hhar/windows.csv.gz` (5 Mo, versionné), le
  moteur n'a besoin de rien d'autre. Pour le reconstruire (autre taille de fenêtre, autres
  variables), télécharger « Activity recognition exp.zip » sur
  https://archive.ics.uci.edu/dataset/344, le décompresser dans `data/hhar/`, puis :

```bash
python -m transfer_forest.data.s6_hhar    # 3 Go à lire, quelques minutes
```

## Découpage des données (`transfer_forest/splits.py`)

Implémente la partie 2 du protocole :

```
cible ──┬── test    (scn.test_frac = 50 %, stratifié, toujours le même)
        └── réserve
               └── pour chaque graine : un ordre de la réserve
                     ├── les n_T premiers : exemples cibles annotés du budget
                     └── le reste : non annoté
```

- **Test** : tiré une fois pour toutes (graine fixe `TEST_SEED`), stratifié sur les
  classes ; il ne sert qu'à l'évaluation. Si le scénario déclare des groupes (`groups_t` :
  un moteur, un utilisateur…), chaque groupe va entier dans le test ou dans la réserve.
- **Budgets** : nombre d'exemples **cibles** annotés n_T = round(p · n_S), pour
  p ∈ `BUDGETS` = {1, 2, 5, 10, 20} % (fraction de la taille de la source, comme
  Segev et al.), et au moins K pour avoir chaque classe. Sur S1 : 108, 216, 541,
  1082, 2164.
- **Tirages emboîtés** : pour chaque graine de `SEEDS` (20 graines), la réserve est
  mise dans un ordre aléatoire dont les K premiers éléments couvrent les K classes ;
  chaque budget prend les n_T premiers, donc D_T(1 %) ⊂ D_T(2 %) ⊂ …

Trois fonctions, qui renvoient des indices dans `scn.Xt` / `scn.yt` :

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

Ce découpage est identique à celui, provisoire, du notebook
`experience_references_s1.ipynb` : mêmes indices de test, mêmes ordres, mêmes budgets.

## Ajouter une méthode

Écrire la classe dans `transfer_forest/methods/`, puis l'ajouter au dictionnaire `METHODS` dans `transfer_forest/methods/__init__.py`. Elle devient alors disponible via `make_method(name)`.

## Tests

```bash
pip install -e ".[dev]"
python -m pytest tests -q
```

## Problèmes fréquents

**`fatal: could not read Username for 'https://gitlab...'`** (dans Colab)
Le dépôt est privé et le clone s'est fait sans jeton. Suivre la procédure du jeton d'accès dans « Dans un notebook (Colab, Jupyter) ». Les erreurs `No such file or directory: 'transfer-forest'` et `does not appear to be a Python project` qui suivent viennent de ce clone raté.

**`ModuleNotFoundError: No module named 'transfer_forest'`**
Le package n'est pas installé dans l'environnement utilisé. Vérifier avec `pip show transfer_forest`, puis relancer `pip install -e .` depuis la racine du dépôt. Dans un notebook, redémarrer le noyau après l'installation.
