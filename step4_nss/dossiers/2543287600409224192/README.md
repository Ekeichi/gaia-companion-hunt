# PM I00391+0017 : naine M à 82 pc avec une orbite de 2,9 ans (candidat naine brune, douteux)

Gaia DR4 2543287600409224192 · 2MASS J00391111+0017388 · PM I00391+0017 · RA 9,7967°, Dec +0,2942° ·
G = 14,98, BP-RP = 2,86, naine M3,5-4, ≈ 82 pc.

Trouvé par la chasse pré-enregistrée (passe 1, `step3_dr4/hunt.py`) : F = 1430 (palier « candidat »),
aucun drapeau. Analysé puis audité séparément (`skeptic/`) ; les deux concluent « candidat douteux ».
Scripts et sorties dans ce dossier.

## Établi

- **Orbite réelle et inédite.** Réajustement indépendant : P = 1071 (+8/−7) j, Δχ² = 7022. Les modèles
  concurrents font tous bien moins bien : accélération seule Δχ² 337, accélération + jerk 1996, orbite
  plus longue que la durée −2976 par rapport à l'orbite, angle de balayage seul 2588 (+12 seulement une
  fois l'orbite ajustée).
- Le RUWE et le bruit en excès s'expliquent par l'orbite. L'accélération publiée par Gaia DR3
  (Acceleration7) est retrouvée en direction et, à 10 % près, en module. Ce n'est pas une confirmation
  indépendante : les époques DR3 sont incluses dans celles de DR4.
- Aucune orbite ni aucun compagnon publiés. Absente de GAMS DR4, des tables NSS de DR4, de WDS, SB9,
  VSX, GCVS et ORB6. Elle figure dans les listes d'étoiles accélérées (Whiting et al. 2023) sans orbite.
  SIMBAD était indisponible le 19/12.

## Pourquoi « douteux » comme naine brune

- **Excentricité et taille de l'orbite dégénérées.** Les deux périastres (2014,83 et 2017,77) ne sont
  pas échantillonnés : e = 0,58-0,97 et a0 = 1,8-4,8 mas. Si le compagnon est sombre, M2 = 49-66 M_Jup
  en médiane, mais 41-117 M_Jup à 95 %.
- **La primaire est trop lumineuse et trop rouge pour une étoile seule** : environ 1 mag au-dessus de
  la séquence principale empirique à sa couleur, ce qui la place dans la queue à 1-5 %. Une paire de
  naines M (M1 ≈ 0,28-0,29, M2 ≈ 0,20 M☉, q ≈ 0,7) reproduit à la fois a0 et la plus grande partie de
  l'écart photométrique.
- Estimation : P(naine brune) ≈ 10-20 %, sans doute moins avec un prior de multiplicité réaliste. Le
  scénario le plus probable est une **binaire de naines M dont l'orbite était inconnue**.

## Ce qui trancherait

1. **Un ou deux spectres haute résolution en rouge ou proche infrarouge** (CARMENES, SPIRou, IRD,
   MAROON-X ; J = 12,0). Si le compagnon est lumineux : système SB2 avec un rapport de flux ≈ 0,4-0,5,
   K1 ≈ 9-15 km/s et K2 ≈ 14-21 km/s. S'il est sombre : raies simples.
2. **Suivi en vitesse radiale de 2027 à 2029.** Pour un compagnon sombre, K1 = 2-6 km/s. Prochain
   périastre en **2029,49 ± 0,10**.
