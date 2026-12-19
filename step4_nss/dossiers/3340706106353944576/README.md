# HD 245040 : une géante en orbite avec une binaire à éclipses (système triple)

Gaia DR4 3340706106353944576 · HD 245040 · BD+11 859 · TYC 709-757-1 · TIC 436009284 ·
2MASS J05343228+1141337 · RA 83,6345°, Dec +11,6927° · G = 9,3, géante K4-5 III, ≈ 815-860 pc.

Trouvé le 19/12/2026 par `step4_nss/photocentre.py` comme faux candidat « compagnon compact » : le
compagnon de la géante était trop lourd pour une étoile ordinaire, et pourtant presque invisible.
L'analyse a été refaite sous quatre angles indépendants (photométrie, dynamique, physique,
catalogues), puis auditée séparément (`sceptique/`).

## Établi

- **Orbite externe** (déjà publiée comme SB1 dans Gaia DR3 ; AstroSpectroSB1 en DR4) :
  P = 857,5 j, e = 0,29, i = 87,7°, K1 = 20,4 km/s, f(M) = 0,66 M☉.
- **Binaire à éclipses interne**, P = 1,18571409 ± 0,00000011 j. Elle est présente dans tous les
  secteurs TESS exploitables de 2018 à 2026 (S6, S71, S72, S98, S1751). Les profondeurs diluées par la
  géante valent 6976 ppm (primaire) et 4052 ppm (secondaire), dans un rapport de 0,58.
- **Le signal vient bien de cette étoile.** Les images de différence TESS sont centrées sur la cible.
  Aucun voisin Gaia ne peut produire ces éclipses (il faudrait une profondeur supérieure à 113 %). Les
  éclipses sont aussi détectées dans les époques Gaia DR4 G, BP et RP à l'éphéméride TESS
  (p < 2,5×10⁻⁴), donc à moins de ~1″.
- **La binaire tourne autour de la géante.** Les instants d'éclipse suivent l'effet de temps de lumière
  prédit par l'orbite Gaia : A = M1/M2 = 0,845 ± 0,027 (bootstrap 95 % : 0,78-0,88). χ² = 168/164,
  contre 1156/165 pour une éphéméride linéaire ; ΔBIC = 90. Le sceptique a fait un audit indépendant
  et trouve le même résultat.
- **Masses dynamiques, sans modèle stellaire** : géante M1 ≈ 1,9-2,0 M☉, paire interne M2 ≈
  2,25-2,29 M☉. Une étoile unique de 2,25 M☉ serait trop lumineuse, puisque la paire ne fournit que
  ~2,5 % de la lumière G. Les deux étoiles sont différentes : la plus probable est une étoile F
  d'environ 1,4 M☉ avec une étoile F tardive ou G d'environ 1,0 M☉. Les âges concordent vers 1,2-1,6 Gyr.
- Le triple est **dynamiquement stable**. La source est aussi **détectée en rayons X** par eROSITA
  (eRASS:3, L_X ≈ 2×10³⁰ erg/s).

## Probable, pas démontré

- **Occultation de la binaire par la géante** dans TESS S98 (novembre 2025). Cinq éclipses
  consécutives manquent (BTJD 3992,52 → 3994,89), et aucune éclipse décalée n'est trouvée. Le flux
  remonte de +1,1 % à la sortie, avec un fond nominal et un centroïde immobile. Tout cela tombe à ~1σ
  de la conjonction prédite (paramètre d'impact 18,8 R☉ < R★ ≈ 23 R☉, P = 0,85). L'entrée n'est pas
  observée (lumière diffusée) et la baisse de flux dépend du pipeline. Si l'occultation est confirmée,
  ce serait un **triple à triple éclipse**. Sa période externe dépasserait celles de la compilation
  TESS de Powell et al. 2026 (maximum 604 j), qui ne couvre ni Kepler ni le sol.
- **Nouveauté.** Ni les éclipses ni la nature triple n'apparaissent dans VSX, GCVS, ZTF, ATLAS,
  ASAS-SN, KELT (classée non variable), Gaia DR3/DR4 vari, Prša et al. 2022, Kostov et al. 2025
  (TESS 10k), Tokovinin MSC, WDS, SB9, les triples LAMOST, Czavalinga et al. 2023, les articles
  DR4 de décembre 2026 lus, ni sur le web. Le 19/12 : arXiv (titres et résumés, 6 noms dont
  l'identifiant Gaia) donne 0 résultat, contre 113 pour le contrôle HD 209458. ADS/SciX en texte
  intégral (`full:` sur les 5 noms) donne 0 résultat, alors que le contrôle `full:"HD 209458"` en donne
  beaucoup. SIMBAD (miroir de Harvard, données au 14/10/2026) connaît l'étoile sous TYC 709-757-1,
  classée binaire spectroscopique, avec une seule référence : Gaia Collaboration, Arenou et al. 2023
  (l'orbite SB1 de DR3). Il ne mentionne ni les éclipses ni le triple, et ne relie pas le nom
  HD 245040, qui vient de l'identification Tycho-2/HD de Fabricius et al. 2002 (VizieR IV/25).
  **Nouveau à notre connaissance.**

## Prédictions

- Occultations de la binaire par la géante : **20 mars 2028**, 27 juillet 2030 (inobservable),
  1er décembre 2032. Fenêtre de ± 5 j tant que l'événement S98 n'est pas confirmé.
- Transit de la binaire devant la géante : 17 janvier 2029 (rasant).
- TESS n'observera pas l'occultation de 2028 selon les pointages publiés.

## Ce qui trancherait

1. **Spectroscopie haute résolution**, idéalement dans le bleu, où la paire fait ~8 % de la lumière
   en B. On attend les raies d'une étoile F à rotation rapide (v sin i ≈ 40-70 km/s, K ≈ 115-135 km/s)
   et une vitesse systémique de la paire en antiphase avec la géante.
2. **Photométrie au sol multibande des éclipses** (V ≈ 9,9) : profondeur ~2-3 % en B contre ~0,7 %
   en I.
3. **Instants d'éclipse en 2027-2028**, à une autre phase de l'orbite externe (O−C attendu ≈ +8 min).
4. Suivre en entier l'occultation de mars 2028.

## Fichiers

- `photometrie/` : éclipses dans TESS (courbes de lumière, images de différence, voisins), époques
  photométriques Gaia, recherche de l'occultation dans S98.
- `dynamique/` : instants d'éclipse, effet de temps de lumière, masses, dates de conjonction.
- `physique/` : SED à trois composantes, modèle de la binaire à éclipses, âges, prédictions.
- `nouveaute/` : catalogues et bases consultés.
- `sceptique/` : audit indépendant.
- `rnaas/` : note de recherche (texte, figure, PDF).

Les données TESS et Gaia brutes ne sont pas versionnées : les scripts les lisent dans
`data/hd245040/` à la racine du dépôt (ou dans `$C3340`).
