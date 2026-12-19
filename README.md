# Gaia DR4 : recherche de compagnons par astrométrie d'époque

Recherche d'orbites képlériennes dans l'astrométrie d'époque de Gaia DR4 (planètes géantes, naines
brunes, étoiles de faible masse), et examen des compagnons trop massifs pour leur lumière dans les
orbites publiées par l'ESA.

## Résultats (19 décembre 2026)

- **HD 245040 (TYC 709-757-1), système triple nouveau à notre connaissance.** Une géante K tourne en
  857 j autour d'une binaire à éclipses de 1,19 j. Le timing des éclipses suit le temps de lumière
  prédit par l'orbite Gaia, ce qui donne des masses dynamiques (1,98 ± 0,15 et 2,29 ± 0,08 M☉).
  Dossier et note RNAAS : [`step4_nss/dossiers/3340706106353944576/`](step4_nss/dossiers/3340706106353944576/).
- **Chasse pré-enregistrée** sur 15 067 étoiles : 1048 candidats au-dessus du seuil gelé, 188 sans
  drapeau, 179 qui passent les tests de vérification. Aucun n'a d'orbite dans Gaia DR4 ; 17 en ont
  une dans DR3, dont 16 à la même période. Il reste 162 orbites absentes des catalogues Gaia, à
  considérer comme des **candidats** (`step3_dr4/hunt/vet_summary.csv`, `published_orbits.csv`).
- **Validation aveugle** sur 800 orbites publiées par Gaia DR4 : période retrouvée à 1 % près pour
  77,5 % d'entre elles, à 5 % pour 93,2 %, à 10 % pour 98,0 % (`step3_dr4/validation_report.txt`).
- **Gaia BH3** : la solution publiée est reproduite avec un ajusteur indépendant
  (`step1-2_gaia_bh3/`).

## Installation

```sh
./setup.sh                                          # Python 3.11 (uv), paquets figés, dépôts tiers dans vendor/
cd step3_dr4 && ../.venv/bin/python test_suite.py   # doit afficher TOUS LES TESTS PASSENT
```

Prérequis : [uv](https://docs.astral.sh/uv/), git, curl. `setup.sh` clone à des commits figés
ExoPlanetLab (GPL-3.0, lecture des époques DR4), epochalypse (pre-release ESA de 12 sources, pour
les tests) et `esa/gaia-bhthree` (données de BH3). Les chemins propres à la machine sont dans
`step3_dr4/paths.py` ; `GAIA_HUNT_DATA=/un/dossier` déplace `vendor/` et `data/`.

## Utilisation

**Chasse** (`step3_dr4/`) :

```sh
W=8 ./night.sh          # passe 1 ; ./night.sh pass2 enchaîne la passe 2 avec le même seuil
```

Dans l'ordre : échantillon null (étoiles ordinaires) et échantillon hunt (étoiles que le modèle
simple ajuste mal), téléchargement des époques, recherche sur le null, injections, gel du seuil,
recherche sur hunt, candidats, puis `summary.py` (vérification de chaque candidat sans drapeau par
`vet.py`, recoupement avec les orbites publiées DR3 et DR4). Le protocole est fixé dans
`preregistration.json` avant toute recherche dans hunt ; `hunt.py` refuse de tourner si l'empreinte
SHA-256 de `dr4lib.py` ou de `hunt.py` ne correspond plus.

**Validation** : `dr4_fetch.py` (orbites publiées et leurs époques), puis
`validate.py scan <n> <workers>` et `validate.py report`.

**Orbites publiées** (`step4_nss/`) : `shortlist.py` cherche les compagnons massifs et sombres dans
`nss_two_body_orbit` + `nss_masses` ; `photocentre.py` compare l'orbite du photocentre à l'orbite
spectroscopique pour séparer compagnons sombres et compagnons lumineux.

## Méthode

- **Résidus.** Le modèle d'étoile seule de DR4 a 6 paramètres (5 astrométriques + pseudo-couleur).
  Les résidus valent r = (I − H) d, donc les colonnes de l'orbite sont projetées par le même
  opérateur avant l'ajustement. Avec 5 paramètres et sans projection, la recherche dérivait vers
  e ≈ 0,945 et ne retrouvait que 0,5 % des orbites publiées.
- **Recherche.** Grille de périodes uniforme en fréquence (au moins 5 points par largeur de pic),
  excentricité et anomalie moyenne raffinées par section dorée, moindres carrés pondérés sur les
  4 constantes de Thiele-Innes.
- **Statistique.** F = Δχ² / s_tr, où s_tr est le χ² réduit des résidus moyennés par transit après
  l'orbite : F ne dépend pas d'un bruit sous-estimé, même corrélé au sein d'un transit. Seuils tirés
  de 6203 étoiles null : « candidat » F > 716,7 (taux de faux positifs 10⁻³), « fort » F > 1701,3.
- **Drapeaux, pas coupures** : signal en angle de balayage, période proche de la durée des données,
  alias de la loi de balayage, e au bord, χ² réduit élevé.
- **À éviter** : un décalage libre par transit absorbe toute orbite (99,998 % d'une orbite de type
  BH3 injectée). Filtrer par `astrometric_excess_noise` élimine précisément les étoiles à compagnon.

## Données

L'astrométrie d'époque n'est pas dans TAP. `dr4_fetch.py` lit d'abord le golden sample Parquet du
CDN ESA (`Golden_sample/EpochAstrometryGoldenSample`, toutes les sources G < 16, lectures HTTP
partielles), puis le service DataLink pour le reste. Les deux donnent des résidus identiques au bit
près (585 sources testées). Pièges de nommage DR4 : `non_single_star` et `has_epoch_astrometry` sont
dans `all_source_flags`, `astrometric_duplicate_source_id` dans `all_source_astrometry`.

## Structure

```
setup.sh, requirements.txt
step1-2_gaia_bh3/    reproduction de Gaia BH3 (bh3_fitter.py, step2_final.py, final_table.py)
step3_dr4/
  paths.py           chemins propres à la machine
  dr4lib.py          résidus DR4, projection, recherche d'orbite
  dr4_fetch.py       requêtes TAP et téléchargement des époques
  hunt.py            chasse : échantillons, recherche, injections, seuil, candidats
  vet.py, summary.py vérification des candidats, recoupement avec DR3/DR4
  night.sh           chasse complète
  preregistration.json, test_suite.py, validate.py
  hunt/              résultats de la chasse
step4_nss/
  shortlist.py, photocentre.py
  dossiers/          un dossier par système examiné en détail
```

## Limites

Les sorties de la chasse sont des candidats, pas des découvertes : la vérification individuelle
reste obligatoire. Le taux de faux positifs nominal est un plancher pour l'échantillon hunt, dont les
étoiles ajustent moins bien le modèle simple que celles du null. Pour les périodes plus longues que
les données, l'excentricité et la taille de l'orbite sont dégénérées.

## Travaux antérieurs

ExoPlanetLab (Hobbs 2026, arXiv:2611.13770) traite l'astrométrie DR4 de la même façon et a servi de
référence pour la recette DataLink et la projection (I − H). Pour les compagnons sombres, le
catalogue GAMS DR4 (Shahaf, Hallakoun et al. 2026, arXiv:2612.15890) est le recoupement de
référence.

## Licence

Code sous licence MIT. Données Gaia : crédit « ESA/Gaia/DPAC ». ExoPlanetLab (GPL-3.0) n'est pas
redistribué ici.
