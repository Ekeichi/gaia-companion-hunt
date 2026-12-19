# Gaia DR4 — chasse aux compagnons par astrométrie d'époque

Reproduction et extension d'une chaîne de détection de compagnons
(planètes géantes, naines brunes, étoiles de faible masse) à partir de
**l'astrométrie d'époque de Gaia DR4**.

Le projet se lit en deux temps :

| étape | objet | état |
|---|---|---|
| **1–2** | reproduire la solution publiée de **Gaia BH3** (repo ESA) puis écrire un ajusteur képlérien indépendant | terminé |
| **3** | mesurer ce que détecte réellement un périodeogramme sur les époques DR4, **geler un seuil avant toute donnée réelle**, puis chercher des candidats | seuil gelé le 19/12/2026 (`preregistration.json`), passes 1 et 2 terminées |
| **4** | piste NSS (`step4_nss/`) : compagnons trop lourds pour leur lumière dans les orbites DR4 publiées | un système triple nouveau à notre connaissance, note RNAAS en préparation |

> **Statut épistémique.** Rien ici n'est une découverte. Les sorties sont des
> **candidats**. Tout cut et tout rejet est journalisé. Le seuil de détection
> est gelé **avant** de toucher aux données réelles, jamais après.

## Résultats au 19 décembre 2026

- **Chasse pré-enregistrée** (`step3_dr4/hunt/`) : 15 067 étoiles cherchées, 1048 candidats au-dessus
  du seuil gelé, 188 sans drapeau. 179 d'entre eux passent les trois tests de `vet.py` (pic unique,
  coupure NSS a0/σ, moitiés cohérentes) : `vet_all_summary.csv`. Aucun n'a d'orbite dans
  `gaiadr4.nss_two_body_orbit`. 17 en ont une dans DR3, dont 16 à la même période
  (`solid_dr3_match.csv`). Il reste donc environ 162 orbites absentes des catalogues Gaia : ce sont
  des **candidats**, à recouper avec SIMBAD et SB9.
- **HD 245040** (`step4_nss/dossiers/3340706106353944576/`) : une géante K sur une orbite de
  857 j autour d'une binaire à éclipses de 1,19 j. Le timing des éclipses suit le temps de lumière
  de l'orbite Gaia, ce qui donne des masses dynamiques. Brouillon de note RNAAS : `rnaas/note.pdf`.

---

## Installation

```sh
./setup.sh                                  # Python 3.11 (uv), paquets figés, dépôts tiers figés dans vendor/
cd step3_dr4 && ../.venv/bin/python test_suite.py   # garde : doit afficher ALL TESTS PASSED
```

Prérequis : Mac Apple Silicon ou Linux (jaxlib n'a plus de version Mac Intel), [uv](https://docs.astral.sh/uv/), git, curl. `setup.sh` clone à des commits figés
ExoPlanetLab (GPL-3.0), epochalypse (pre-release ESA des 12 sources) et `esa/gaia-bhthree`
(données de BH3) dans `vendor/`, non versionné. Tous les chemins machine sont dans
`step3_dr4/paths.py`. `GAIA_HUNT_DATA=/un/dossier` déplace `vendor/` et `data/` (cache des
époques DR4), pour partager un seul cache entre plusieurs worktrees.

Les époques DR4 se téléchargent en anonyme (`dr4_fetch.py`, `hunt.py fetch`). Seul
`dr4_auth.py` (file TAP dédiée) demande un compte de l'archive, lu dans `GAIA_USER` /
`GAIA_PASSWORD`.

## La chasse (`step3_dr4/hunt.py`)

```sh
cd step3_dr4 && PY=../.venv/bin/python
$PY hunt.py sample null 0 400000      # étoiles ordinaires (tranche aléatoire de random_index)
$PY hunt.py sample hunt 0 3000000     # étoiles que le modèle simple ajuste mal
$PY hunt.py fetch null && $PY hunt.py fetch hunt
$PY hunt.py search null               # Δχ² sur le null
$PY hunt.py inject 3                  # complétude : orbites injectées dans le null
$PY hunt.py freeze                    # seuil gelé selon preregistration.json
$PY hunt.py search hunt               # refusé tant que le seuil n'est pas gelé
$PY hunt.py candidates                # -> hunt/candidates.csv (candidats, jamais découvertes)
```

Le protocole (échantillons, paliers de taux de faux positifs, drapeaux) est fixé dans
`step3_dr4/preregistration.json` **avant** toute recherche dans l'échantillon hunt, avec
l'empreinte SHA-256 de `dr4lib.py` et `hunt.py`.

---

## Résultat principal

Validation **aveugle** sur les orbites déjà publiées dans
`gaiadr4.nss_two_body_orbit` : le fitter ne reçoit ni la période, ni
l'excentricité, ni l'amplitude. Tout sort du périodeogramme.

**800 orbites, 800 traités, 0 échec :**

| tolérance sur la période | réussites |
|---|---|
| < 1 % | **620 / 800 (77,5 %)** |
| < 2 % | 666 / 800 (83,2 %) |
| < 5 % | **746 / 800 (93,2 %)** |
| < 10 % | 784 / 800 (98,0 %) |

Ratio médian P_récupéré / P_publié : **1,0000**
Dispersion : 0,052 dex — χ²/dof médian du fit : 1,90

Trois sources de référence (échantillon pre-release de l'ESA) :

| source | P récupéré | P publié | ratio | a0 récupéré | a0 publié |
|---|---|---|---|---|---|
| HD 114762 | 83,83 j | 83,92 | 0,999 | 1,854 mas | 1,847 |
| Gaia-4 | 579,00 j | 581,28 | 0,996 | 0,257 | 0,264 |
| Gaia BH3 | 3831,95 j | 4142,85 | 0,925 | 25,30 | 26,89 |

> BH3, dont la période (11,6 ans) **dépasse la baseline** (5,5 ans), est le cas
> attendu comme dégénéré : l'astrométrie seule contraint mal sa période. Le
> ratio 0,925 est conforme, pas un défaut.

---

## La correction qui a tout changé

Première validation sur 390 orbites : **0,5 %** de périodes correctes. Le
diagnostic :

```
e_rec = 0.945   sur CHAQUE source
```

`0,945` était **la borne supérieure de mon propre optimiseur**. Quand l'optimum
de 390 problèmes indépendants vient se coller au bord du domaine autorisé, ce
n'est pas la nature qui parle, c'est le code.

**Cause : deux erreurs cumulées** dans la lecture des époques DR4.

1. **Mauvais ajustement simple-étoile.** `centroid_pos_al` est la position
   brute le long du balayage, pas un résidu. Il faut retirer le modèle
   simple-étoile — et le modèle DR4-like a **6 paramètres** (les cinq
   astrométriques + un terme de pseudo-couleur), pas 5. Avec 5 paramètres le
   résidu laisse **90 mas** ; avec 6 il laisse **1,24 mas**.

2. **Aucune projection.** Les résidus valent `r = (I − H)·d`, donc le modèle
   d'orbite doit être projeté par le **même** opérateur avant comparaison :

   ```
   H = X (Xᵀ W X + Λ)⁻¹ Xᵀ W        K = (Xᵀ W X + Λ)⁻¹ Xᵀ W
   modèle projeté = (I − H)·(dra·sinψ + ddec·cosψ)
   ```

   Comparer l'orbite **nue** aux résidus est faux dès que l'orbite recouvre un
   terme simple-étoile — dérive linéaire, ellipse de parallaxe. C'est
   exactement ce qui faisait dériver la recherche vers `e = 0,945`.

Après correction : **0,5 % → 93,2 %**.

---

## Méthode

### Recherche

- **Période** : grille **uniforme en fréquence** (ν = 1/P), avec au moins
  **5 points par largeur de pic** (largeur ≈ 1/baseline). Une grille uniforme
  en log P — l'erreur initiale — n'y satisfait que pour P ≳ 1 an.
- **Excentricité et anomalie moyenne** : raffinement 1-D alterné (section
  dorée) sur chaque cellule (P, e). Le puits en **e** est aussi étroit que
  celui en M0 aux fortes excentricités.
- **Ajustement** : moindres carrés pondérés sur les 4 amplitudes de
  Thiele-Innes, sur les colonnes projetées.

### Modèle de bruit

| fichier | erreur médiane | χ²/dof sur étoiles sans compagnon |
|---|---|---|
| pre-release ESA | 0,087 mas | **0,95 – 1,08** ✅ |
| `epochast.dat` | 0,135 mas | sur-gonflé (facteur ≈ 1,56) |

→ **source retenue : les erreurs du pre-release.**

### Suite de tests (`test_suite.py`)

Code de sortie non nul si un test échoue — utilisable comme garde avant
campagne.

```
T1  HD 114762 (P < baseline)   P     83.88/83.90 (x0.9998)   PASS
T1  Gaia-4    (P < baseline)   P    572.13/571.30 (x1.0014)  PASS
T1  Gaia BH3  (P > baseline)   chi2/dof = 1.0578 a la verite  PASS
T2  offset par transit non invoque                            PASS
T2  l'offset retire 100 % d'une orbite BH3 injectee           PASS
T3  null sans bruit -> dchi2 = 0                             PASS
T3  erreurs prerelease -> chi2/dof ~ 1 sur 8/8 etoiles propres PASS
```

---

## Le piège à ne pas rouvrir

Un **offset libre par transit absorbe toute orbite** : mesuré, il retire
**99,9981 %** d'une orbite BH3 injectée. Il ne doit **jamais** être utilisé en
détection. Corollaire : ne pas filtrer ni gonfler les erreurs par
`agis_source_excess_noise` — un compagnon l'augmente, donc s'en servir comme
critère de propreté élimine précisément ce qu'on cherche (BH3 a la plus grande
valeur du jeu : 6,583 mas).

---

## Accès aux données

`epoch_astrometry` **n'est pas dans l'interface TAP principale** : la table
fait 62 To et passe par **DataLink**.

```
POST https://gea.esac.esa.int/data-server/data
  ID=<source_ids séparés par des virgules>
  RELEASE=Gaia DR4
  RETRIEVAL_TYPE=EPOCH_ASTROMETRY
  DATA_STRUCTURE=DATAMODEL_STANDARD
  FORMAT=votable
  VALID_DATA=false
  USE_ZIP_ALWAYS=true
```

Réponse : une archive ZIP avec un VOTable XML par source (~65 Ko/source).

Plus rapide : le **golden sample** du CDN (`Golden_sample/EpochAstrometryGoldenSample`,
Parquet, toutes les sources G < 16, ~100 Mo/s, lectures HTTP partielles) ; `dr4_fetch`
le lit d'abord et garde DataLink (~30 s/source) pour ce qui manque. Résidus identiques
au bit près sur 585 sources téléchargées des deux façons.

TAP pour choisir les étoiles, DataLink pour récupérer les époques. Requêtes
ADQL complètes et justifiées dans `RAPPORT_MATIN.md` et `ADQL_DR4.md`.

**Pièges de nommage DR4** (vérifiés dans le data model, plusieurs de mes
suppositions étaient fausses) :
`non_single_star` et `has_epoch_astrometry` sont dans **`all_source_flags`**,
`astrometric_duplicate_source_id` dans **`all_source_astrometry`** — pas dans
`gaia_source`. `astrometric_params_solved` n'existe pas.

---

## Structure

```
step1-2_gaia_bh3/     reproduction de BH3 + ajusteur maison
step3_dr4/
  paths.py            ★ seul fichier qui dépend de la machine (vendor/, data/)
  hunt.py             ★ chasse de bout en bout (échantillons, recherche, seuil, candidats)
  preregistration.json ★ protocole gelé avant la chasse
  huntlib.py          colonnes du modèle astrométrique, WLS, injection
  reallib.py          lecture du pre-release, décomposition intra-transit
  dr4lib.py           ★ pipeline DR4 correct : fit 6p + projection (I−H)
  search2.py          périodeogramme (grille en fréquence, raffinement e/M0)
  validate_dr4b.py    ★ validation aveugle sur les orbites publiées
  test_suite.py       ★ suite de tests (garde avant campagne)
  dr4_auth.py         client TAP authentifié (file dédiée)
  dr4_fetch.py        téléchargement des époques (CDN golden sample, DataLink en secours)
  fetch_null.py       échantillon null réel, paginé par plage de source_id
  RAPPORT_MATIN.md    ★ rapport complet
  night.sh            passe de nuit (W=<cœurs> pour limiter la charge)
  vet.py              tests numériques d'un candidat
  *_report.txt        sorties brutes de chaque étape
step4_nss/
  shortlist.py        piste A, exploratoire : compagnons sombres massifs dans les orbites
                      publiées par l'ESA (nss_two_body_orbit + nss_masses, depuis le CDN)
```

---

## Ce qui n'est PAS valide

| élément | raison |
|---|---|
| `threshold_v1` (Δχ² > 25) | campagne lancée avec une grille à 6 points en M0 → sous-estimé. Conservé pour mémoire, **invalidé**. |
| 10 000 nuls + 840 injections (version 1) | calculés avec la recherche d'avant la correction de projection. Statistique disparue. |
| `threshold_v2.json` | voir `threshold_v2_REJECTED.json` |

**Aucun seuil définitif n'est gelé.** Le null réel (1 513 étoiles DR4
téléchargées) doit d'abord être analysé avec la recherche finale.

---

## Antériorité

**Ce travail n'est pas original** et il faut le dire. Pendant la session, un
paquet publié a été trouvé : **ExoPlanetLab** (D. Hobbs, arXiv:2611.13770,
10 nov. 2026, GPL-3.0, Zenodo) fait le même travail — astrométrie DR4,
Thiele-Innes, VR, MCMC imbriqué, tests d'injection — et le valide sur **les
trois mêmes sources**. Il a servi d'**oracle de référence** : c'est en lisant
son code qu'ont été obtenues la recette DataLink et la formule de projection
`(I − H)`. Voir aussi **Octofitter** et **kima**, cités par le même papier.

À citer : Hobbs (2026), arXiv:2611.13770.

---

## Reproductibilité

**Reproductible** : requêtes ADQL, endpoints, versions des paquets, code,
graines aléatoires, listes de sources.

**Non inclus dans ce dépôt** (volumineux, reproductibles) : les jeux de données
générés (`*.pkl`, `*_data.npz`) et les époques DR4 (`dr4_epochs/`, 91 Mo,
téléchargeables via `dr4_fetch.py`).

**Dépendances** : figées dans `requirements.txt` (Python 3.11, numpy, scipy, astropy,
matplotlib, jax, jaxoplanet, **`gaiasupdate==0.1.2`** — la 1.1.x change l'API), plus les
trois dépôts tiers clonés par `setup.sh`.

---

## Licence et données

Code sous MIT. Données Gaia : suivre les instructions d'attribution de l'ESA
(crédit « ESA/Gaia/DPAC »). Le paquet tiers ExoPlanetLab est en **GPL-3.0** et
n'est **pas** redistribué ici.
