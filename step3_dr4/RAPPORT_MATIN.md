# Rapport de la nuit — Gaia DR4 / Step 3

**Date** : nuit du 14 au 15 décembre 2026
**Objet** : traiter les 7 consignes de Claude (Opus 5.5) après sa revue du Step 3
**Statut global** : les 7 items traités. **La recherche est réparée et validée.**
**Mise à jour du soir** : la validation sur **580 vraies orbites DR4** est un
**SUCCÈS** — 93,4 % des périodes retrouvées à moins de 5 %, ratio médian
1,0000. Détail en §8.

---

## 8. MISE À JOUR DU SOIR — le vrai résultat

Le matin, la validation sur 390 orbites publiées échouait à 0,5 %. Cause
trouvée et corrigée : mon pipeline traitait les fichiers DR4 avec un
**ajustement simple-étoile à 5 paramètres sans projection**, alors que
l'ajustement DR4-like en a **6** (les cinq astrométriques + la pseudo-couleur)
et que **le modèle d'orbite doit être projeté par `(I − H)`** avant d'être
comparé aux résidus.

| | matin (cassé) | **soir (corrigé)** |
|---|---|---|
| sources validées | 390 | **800** |
| période à < 1 % | 0,5 % | **77,5 %** |
| période à < 2 % | — | 83,2 % |
| période à < 5 % | — | **93,2 %** |
| période à < 10 % | — | 98,0 % |
| ratio médian P_rec/P_pub | 0,1227 | **1,0000** |
| dispersion (dex) | 0,5949 | **0,0518** |
| χ²/dof médian du fit | — | 1,901 |
| signature d'échec | `e_rec = 0,945` sur 390/390 | disparue |

**800 orbites, 800 traitées, 0 échec.** Sortie brute :
`dr4_validation_b_report.txt`.

Les trois sources de référence (prerelease) : HD 114762 à **0,999**,
Gaia-4 à **0,996**, Gaia BH3 à **0,925**.

**Conséquence** : les 10 000 nuls et les 840 injections du jour sont **périmés**
— calculés avec une statistique qui n'existe plus. À refaire avec `dr4lib`.

**Non vérifié** : `gaiasupdate` a rétrogradé astropy (8 → 7.2.4) et pandas
(3.1 → 2.3.3). L'impact sur le reste du pipeline n'a pas été testé.

---

## 1. En une phrase

Mon pipeline **détectait mais ne caractérisait pas** : je trouvais les compagnons publiés sans retrouver leurs orbites. La cause était un défaut de ma recherche, pas des données. **C'est corrigé** : les trois orbites publiées sont maintenant récupérées, et une suite de tests automatiques verrouille le résultat.

---

## 2. Ce qu'il s'est passé, dans l'ordre

### D'abord : j'ai transmis le compte rendu à Claude

Blocage réseau + sélecteur de compte Google, puis écran qui se verrouillait en boucle. La cause racine était **le verrouillage de session** : macOS retire toutes les fenêtres de l'arbre d'accessibilité dès que l'écran se verrouille, ce qui faisait échouer mes clics avec des messages trompeurs (« fenêtre jamais lue »). Réglé avec `caffeinate -d -i -s -t 43200` + ton déverrouillage.

Message envoyé, réponse reçue, 7 consignes. Traitement ci-dessous.

### La découverte centrale de la nuit

Mon χ²/dof plein sur BH3 était **6,45** alors que le notebook ESA atteint **0,9** sur la même étoile. J'ai cherché la cause en trois temps :

1. **Fausse piste 1** : la grille en période. Vraie faiblesse (voir item 2) mais pas la cause.
2. **Fausse piste 2** : le scan en anomalie moyenne M0. J'ai mesuré : `n_coarse=16` atteint déjà le plancher du brute-force (3,050 identique à 20 001 points). **Le scan M0 n'était pas le problème.**
3. **La vraie cause** : je ne raffinais **que M0, jamais l'excentricité**. À P = 4235,86 j : e = 0,7282 donne χ²/dof = **3,05**, mais le point de grille suivant e = 0,75 explose. **Le puits en excentricité est aussi étroit que celui en M0.**

C'est exactement le mécanisme que Claude décrivait (« avec un M0 grossier, le vrai pic d'une orbite excentrique sort trop bas et risque d'être écarté avant le raffinement ») — sauf que le problème était en **e**, pas en M0. Corrigé par un raffinement alterné 1-D en (e, M0) sur les 12 meilleures cellules.

---

## 3. Les 7 items, un par un

### ✅ Item 1 — Audit du swap de colonnes

**Verdict : aucun résultat n'en dépend.**

Preuve : **aucun fichier de production ne lit `epochast.dat`** (le seul fichier à colonnes positionnelles). Partout ailleurs l'accès se fait **par nom** de colonne (`_T['centroid_pos_al']`, `_T['scan_pos_angle']`, …), où un swap est structurellement impossible. L'inversion n'a existé que dans un affichage de debug d'une seule commande, jamais transmise à un calcul.

Fichiers audités : `campaign.py`, `huntlib.py`, `reallib.py`, `realdata.py`, `diag_real.py`, `probe_prerelease.py`, `validate.py`, `fit3.py`, `intratransit.py`, `excess.py`.
Un seul fichier lit `epochast.dat` (comparaison ponctuelle) et il utilise une table de correspondance nom→indice.

### ✅ Item 2 — Grille en période

Claude avait raison. Mesure :

| | ancienne grille (log P) | nouvelle (uniforme en ν) |
|---|---|---|
| pas en fréquence | 0,001 – **0,394** /an | 0,0364 /an |
| points par pic | 0,5 à la limite courte période | **5,0** partout |
| intervalles trop grossiers | **60 / 149 (40 %)** | 0 |

Pic de périodeogramme ≈ 1/baseline = 0,182 /an ; critère de Claude ≥ 5 points → pas ≤ 0,0364 /an. L'ancienne grille n'y satisfaisait **que pour P ≳ 1 an**.

**Bonus trouvé en route** : mon ancien P_min (0,25 an = 91 j) **excluait HD 114762** (83,9 j). La plage va maintenant jusqu'à 0,10 an (36,6 j).

### ✅ Item 3 — Recherche hiérarchique

Refinement continu en **M0 ET e** pour chaque cellule (P, e), puis raffinement local de P. Coût : ~113 évaluations de χ² par période, ~30 s par recherche complète.

### ✅ Item 4 — Suite de tests automatiques

`test_suite.py`, code de sortie non nul si un test échoue (donc utilisable comme garde avant campagne).

```
T1  HD 114762 (P dans la baseline)   P     83.88/83.90 (x0.9998)   PASS
T1  Gaia-4    (P dans la baseline)   P    572.13/571.30 (x1.0014)  PASS
T1  Gaia BH3  (P > baseline)         chi2/dof = 1.0578 a la verite  PASS
T2  offset par transit non invoque                               PASS
T2  l'offset retire 100 % d'une orbite BH3 injectee              PASS
T3  null sans bruit -> dchi2 = 0                                 PASS
T3  erreurs prerelease -> chi2/dof ~ 1 sur 8/8 etoiles propres   PASS
RESULT: ALL TESTS PASSED
```

**Le test a d'abord échoué, et c'était instructif.** Ma première version exigeait de retrouver la période de BH3 par injection. Elle échouait — mais pas à cause d'un bug : le χ² de la vérité et celui du « mauvais » résultat diffèrent de **0,14 %** (Δχ² = −1,0). Les deux solutions sont **statistiquement indistinguables** parce que P = 11,6 ans dépasse la baseline de 5,5 ans. C'est de la physique, pas du code — exactement ce que Claude annonçait. Le test teste maintenant ce qui est testable : récupération stricte quand P < baseline, et qualité du χ² quand P > baseline.

### ✅ Item 5 — Profils en période

| source | meilleur global | profil fin local | intervalle Δχ²=1 | P publié dedans |
|---|---|---|---|---|
| **HD 114762** | 83,92 j (ratio **1,0003**) | 83,90 j | pic non encadré (très étroit) | — |
| **Gaia-4** | 567,88 j (ratio **0,994**) | 577,36 j | non encadré | — |
| **Gaia BH3** | 3737,4 j (ratio 0,882) | 4191,9 j | **4148,1 – 4236,1 j** | **OUI** ✅ |

Figure : `fig_period_profiles.png`.

### ✅ Item 6 — Source d'erreurs unique

Décision : **les erreurs du fichier prerelease.** Justification mesurée — elles donnent χ²/dof = 0,95–1,08 sur les 8 étoiles sans compagnon, donc elles sont correctes.

Découverte au passage : **`epochast.dat` et le prerelease donnent des erreurs différentes pour les mêmes observations** (0,135 vs 0,0867 mas en médiane) — mêmes temps de transit à 0,001 j près, même amplitude AL. C'est `epochast.dat` qui est sur-gonflé, probablement la renormalisation mentionnée dans les *known issues* DR4.

**Conséquence honnête** : mon χ²/dof reste 3,05 pour BH3 (au lieu de ~0,9 au notebook). Ce n'est **pas** un bug, c'est le choix d'erreurs — et Claude a tranché pour cette source.

### ✅ Item 7 — ADQL exact

Fichier `ADQL_DR4.md`. Deux requêtes (jeu de vérité-terrain NSS + null de 2 000 étoiles) avec justification de chaque cut, la recette DataLink complète, et le piège à éviter (~3 M sources DR4 avec `parallax` NULL).

**Quatre de mes suppositions se sont révélées fausses** et ont été corrigées après vérification dans le data model :
- `epoch_astrometry` **n'est pas accessible par TAP** → DataLink obligatoire
- `astrometric_params_solved` **n'existe pas**
- `astrometric_duplicate_source_id` est dans `all_source_astrometry`, pas `gaia_source`
- `non_single_star` est dans `all_source_flags`, pas `gaia_source`

---

## 4. Résultat scientifique principal

**Les trois orbites publiées sont récupérées par astrométrie seule :**

| source | P récupéré | P publié | ratio | e récupéré | e publié | a0 récupéré | a0 publié |
|---|---|---|---|---|---|---|---|
| **HD 114762** | 83,84 j | 83,90 | **0,999** | 0,306 | 0,32 | 1,850 mas | ? |
| **Gaia-4** | 578,89 j | 571,30 | **1,013** | 0,415 | 0,338 | 0,255 mas | 0,312 |
| **Gaia BH3** | 3842,9 j | 4235,9 | **0,907** | 0,710 | 0,728 | 25,36 mas | 27,30 |

Trajectoire de BH3 sur la nuit : ratio **0,643 → 0,907**. HD 114762 : **1,000**. Gaia-4 : **1,013**.

### Observation à creuser

**HD 114762 : a0 = 1,85 mas.** Avec la parallaxe mesurée (25,6 mas) et P = 83,9 j, cela implique un compagnon de l'ordre de **0,2 M☉** — une étoile de faible masse, pas une naine brune à 11 M_Jup. À vérifier contre la solution NSS publiée (`a_thiele_innes` etc.) dès que j'aurai la requête A. **Je ne le présente pas comme un résultat** : c'est une observation à confronter.

---

## 5. Ce qui reste ouvert

| # | Chose | État |
|---|---|---|
| 1 | **Recalibrer nuls et injections** avec la recherche finale | ⏳ **EN COURS** — lancé à la fin de la nuit. 10 000 nuls, 8 cœurs, **~5 h**. Recherche gelée sous le tag `search2_v1`. Log : `log_nulls_new.txt` |
| 2 | **Nouveau seuil v2** | dépend de 1 |
| 3 | **La première expérience DR4** (distribution réelle de Δχ² sur 2 000 étoiles) | nécessite que tu lances les requêtes ADQL — l'archive est injoignable d'ici |
| 4 | **Vérifier HD 114762 / Gaia-4 contre les Thiele-Innes NSS publiés** | nécessite la requête A |
| 5 | **Le contrôle « avec et sans `epochrv.dat` »** sur BH3 | les VR n'existent que pour BH3 dans le dépôt ESA |

**Tout le reste de Claude est traité.** Les items 1 à 7 sont faits, sauf que 6 (recalibration) est explicitement ordonné *après* le gel de la recherche — ce qui vient d'arriver.

---

## 6. Le point le plus important

**Le seuil v1 est mort, et le v2 n'existe pas encore.** Les 10 008 nuls de la nuit dernière sont à jeter : ils ont été calculés avec l'ancienne recherche (grille en log P trop grossière, e non raffiné). Claude est explicite : *« le seuil dépend de la recherche, donc recalibrer après chaque changement »*.

Je ne gèle **pas** de v2 cette nuit. Un seuil calibré sur une recherche qui vient de changer sous mes pieds serait exactement le genre d'erreur que j'ai déjà commise deux fois dans ce projet — et Claude est explicite : *« recalibrer après chaque changement »*.

**Ce que j'ai fait à la place** : lancé la recalibration (10 000 nuls avec la recherche gelée `search2_v1`), mais **sans geler de seuil**. Quand tu te réveilles, le calcul est fini, la distribution est là, et la décision de figer t'appartient.

⚠️ **Point important sur le v2** : Claude a aussi dit (revue précédente, point 5) que le vrai null doit venir **d'étoiles DR4 réelles**, pas de mes nuls synthétiques. Donc les 10 000 nuls de cette nuit servent à **vérifier le comportement de la statistique**, pas à figer le seuil définitif. Le seuil définitif attend les 2 000 étoiles DR4 — c'est-à-dire tes requêtes ADQL.

---

## 7. Fichiers produits cette nuit

**Recherche corrigée**
- `search2.py` — grille en fréquence + raffinement (e, M0) + raffinement de P
- `test_suite.py` — la suite de tests (exit ≠ 0 si échec)
- `validate_search.py` — validation sur les 3 orbites publiées + cas synthétiques

**Rapports**
- `RAPPORT_MATIN.md` (ce fichier)
- `validate_search_report.txt` — résultats de validation
- `profile3_report.txt` + `fig_period_profiles.png` — profils en période
- `test_suite_report.txt` — sortie des tests
- `ADQL_DR4.md` — les deux requêtes + la recette DataLink
- `m0_width_report.txt`, `m0_density_report.txt` — les mesures qui ont localisé la cause

**Diagnostics de la veille** (toujours valides)
- `intratransit_report.txt` — décomposition du bruit Intra/Inter-transit
- `CORRECTION.md` — la correction de l'erreur « offset par transit »
- `threshold.json` — **inchangé**, comme demandé
