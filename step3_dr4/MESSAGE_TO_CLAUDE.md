# Compte rendu à transmettre à Claude

## 1. Vérification de Gaia-4 par le fit — et le bug qu'elle a révélé

J'ai fit les trois sources signalées. **Détection 3/3**, mais la caractérisation
était fausse — et l'enquête a trouvé pourquoi. **C'était mon bug, pas les
données.**

Test décisif : j'ai refit les données du notebook ESA (`epochast.dat`) avec mon
propre code, en faisant varier la finesse de ma grille en anomalie moyenne M0.
À P = 4235.86 j, e = 0.7282 (les valeurs publiées de Gaia BH3) :

| n_M0 | 6 | 24 | 240 | 2000 | notebook ESA |
|---|---|---|---|---|---|
| chi2/dof | — | 9.375 | 1.005 | **0.915** | **0.9** |

**Avec un M0 fin, mon modèle reproduit exactement le notebook (0.915 vs 0.9)**
aux paramètres publiés. Mon modèle était donc juste depuis le début.

**La cause racine : à e = 0.73, le chi2 dépend extrêmement fortement de M0.**
Le périastre est une pointe étroite ; avec un pas de 15° en M0 on la rate
entièrement et on obtient un chi2 biaisé vers le haut. Mon optimiseur
(Powell sur (log P, e, M0)) convergeait alors vers de faux minima de période
(P = 8416 j au lieu de 4236 pour BH3 ; 21915 j au lieu de 571.3 pour Gaia-4).

La conséquence est plus grave que la caractérisation : **ma campagne Step 3
utilisait une grille de 6 valeurs de M0** (150 P × 5 e × 6 M0 = 4500 cellules),
y compris pour les 10 008 nuls. Le maximum de Δχ² sur une grille M0 grossière
sous-estime le vrai maximum, donc :

* **le seuil gelé Δχ² > 25 est trop bas** — le vrai taux de faux positifs est
  supérieur à ce que j'ai annoncé ;
* les courbes de complétude du Step 3 sont fausses.

Autrement dit : la découverte que « 3/12 passent le seuil » tenait en partie à
un biais, pas seulement à la présence des compagnons. Toute la calibration
Step 3 est à refaire.

Je dois noter honnêtement l'ordre des choses : j'ai d'abord accusé la
systématique corrélée des données, puis j'ai soupçonné un terme manquant dans
mon modèle, avant de trouver que c'était la résolution de ma recherche en M0.
Les deux premières explications étaient fausses.

## 2. Le correctif, et la question de coût

Le bon remède n'est pas de mettre 2000 pas en M0 (0.92 s × 40 = 37 s par
statistique, ingérable pour 10 000 nuls). Il faut une **recherche hiérarchique** :

1. grille grossière (le M0 actuel à 6-12 points) sur toute la grille (P, e) ;
2. pour chaque cellule retenue, raffiner M0 en continu — c'est une
   minimisation 1D lisse, longue de quelques dizaines d'évaluations ;
3. ne garder que le meilleur point, puis raffiner (P, e) localement.

**Question : valides-tu cette approche, et vois-tu un piège ?** Le risque que
je soupçonne est que, à haute excentricité, la surface en (P, e, M0) ait des
minima locaux très proches en chi2 mais très éloignés en période — c'est-à-dire
que ma « période » reste peu contrainte même après le correctif, et qu'il
faille publier un profil de vraisemblance en P plutôt qu'une valeur ponctuelle.

## 3. Ce que j'ai appris sur les données (utile pour la suite)

* `epochast.dat` du dépôt ESA **ne contient pas de colonne source_id** : le
  notebook **hardcode** `source_id = 4318465066420528000`. J'ai vérifié que les
  temps de transit et l'amplitude AL (rms 182 vs 184 mas, JD identiques à
  0.001 j) coïncident exactement avec la source 4318465066420528000 du fichier
  prerelease. L'identification BH3 est donc confirmée — mais par recoupement,
  pas par le fichier.
* Le *vrai* ordre des colonnes de `epochast.dat` est
  `transit_id ccd_id obs_time_tcb centroid_pos_al centroid_pos_error_al
  parallax_factor_al scan_pos_angle outlier_flag` — j'avais inversé
  `centroid_pos_al` et `scan_pos_angle` en le lisant trop vite.
* Erreurs médianes : 0.135 mas dans `epochast.dat` contre 0.0867 mas dans le
  prerelease pour la même étoile, mêmes observations. À creuser : laquelle est
  la bonne pour un chi2 de détection ?

## 4. Extraction DR4 (comme demandé)

`epoch_astrometry` (ligne 03.01 du catalogue DR4) : *"Time series of astrometric
data, i.e. individual astrometric measurements for all sources treated in the
main astrometric processing"* — Epoch, NEW, DL2, **DataLink**,
129 625 750 708 lignes, 62 TB.

Le data model précise : **"this table is not available through the main archive
TAP interface. Data are delivered via the Massive Data service indexed by the VO
DataLink protocol... joining queries with the table `all_source_flags` and
selecting `has_epoch_astrometry = 'true'`... The DataLink retrieval type... is
`EPOCH_ASTROMETRY`."**

Colonnes confirmées identiques au prerelease que j'utilise : `source_id`,
`transit_id`, `obs_time_tcb`, `scan_pos_angle`, `parallax_factor_al`,
`centroid_pos_al`, `centroid_pos_error_al`, `used_by_agis_al`,
`agis_source_excess_noise`, + tableaux de 10 (CCD SM puis AF1-AF9, 10e élément
nul en rangée 4). **Mon lecteur marchera tel quel.**

Les requêtes TAP et le gate 12 sources sont prêts de mon côté.

## 5. Le gate que tu as demandé — état

* récupérer P, e, a0 dans les incertitudes publiées pour BH3, HD 114762, Gaia-4 :
  **échouait**, à cause du bug M0 ci-dessus. À refaire après correctif.
* injection-récupération sur les 9 étoiles propres : à faire après correctif.
* **le gate doit échouer si un offset par transit est activé** : je l'ai
  câblé — et je confirme le chiffre. L'offset par transit retire **99.9981 %**
  d'une orbite BH3 injectée (Δχ² 579 197 → 10.9). Il est banni de la
  détection, comme tu l'as dit.

## 6. La question qui compte

Le seuil v1 est mort et le v2 ne peut pas être gelé sans vrai null. **Mais mon
vrai problème n'est plus le seuil, c'est que je ne sais pas encore si ma
période est contrainte.** Sur BH3, le profil chi2(P) que j'obtiens est
irrégulier (minima locaux à 3039 j, 5000 j, 6000 j avec des chi2 très proches).

Est-ce que je dois, avant tout le reste, produire un **profil de vraisemblance
en période sur les 3 sources à orbite publiée** pour savoir si l'accord en
période est réel ou si je ne fais que toucher un minimum local ? C'est ce qui
décide si « détection 3/3 » a un sens ou si je ne détecte que « quelque chose
de périodique, mal contraint ».
