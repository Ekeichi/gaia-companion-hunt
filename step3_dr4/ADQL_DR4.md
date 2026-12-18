# Requêtes DR4 exactes (Claude #7)

Tout est vérifié dans le data model GDR4 (`gea.esac.esa.int/archive/documentation/GDR4/`),
pas deviné. Les noms de tables et de colonnes sont ceux du data model.

---

## Fait critique à connaître avant tout

`epoch_astrometry` **n'est pas une table TAP**. Le data model (section 25.3.1) :

> *"Note: this table is not available through the main archive TAP interface. Data
> are delivered via the Massive Data service indexed by the VO DataLink protocol
> and described in Chapter 23. For example this can be actioned in the archive user
> interface by joining queries with the table `all_source_flags` and selecting
> `has_epoch_astrometry = 'true'`. The DataLink retrieval type to specify for this
> product in programmatic archive access via the Astroquery Gaia Python package is
> `EPOCH_ASTROMETRY`."*

Donc : **TAP pour choisir les étoiles, DataLink pour récupérer les époques.**
Produit 03.01 du catalogue DR4 : Epoch / NEW / DL2 / Astrometry / **DataLink** /
129 625 750 708 lignes / 62 TB.

---

## Requête A — le jeu « réponses connues » (orbites publiées)

```sql
SELECT t.source_id,
       gs.phot_g_mean_mag,
       gs.ra, gs.dec,
       t.solution_type,
       t.period           AS period_d,
       t.eccentricity     AS ecc,
       t.semi_major_axis  AS a_mas,
       t.t_periastron,
       t.a_thiele_innes, t.b_thiele_innes,
       t.f_thiele_innes, t.g_thiele_innes,
       t.arg_periastron, t.pos_ascending_node, t.inclination,
       t.parallax, t.pmra, t.pmdec,
       t.astrometric_jitter,
       t.significance
FROM   gaiadr4.nss_two_body_orbit AS t
JOIN   gaiadr4.gaia_source     AS gs ON gs.source_id = t.source_id
WHERE  t.solution_type IN ('Orbital',
                           'OrbitalAlternative',
                           'OrbitalPoorlyConstrained',
                           'OrbitalTargetedSearch',
                           'OrbitalTargetedSearchValidated',
                           'AstroSpectroSB1')
  AND  t.period          IS NOT NULL
  AND  t.eccentricity    IS NOT NULL
  AND  t.a_thiele_innes  IS NOT NULL
  AND  t.period BETWEEN 30 AND 4000
  AND  gs.phot_g_mean_mag < 15
ORDER BY gs.phot_g_mean_mag
```

**Pourquoi ces colonnes :** `a_thiele_innes` … `g_thiele_innes` sont **les 4
coefficients de Thiele-Innes (A, B, F, G)** — exactement la paramétrisation de mon
fitter. La comparaison se fait donc coefficient par coefficient, sans
réinterprétation. Le data model précise qu'ils ne sont ajustés que pour
`Orbital`, `OrbitalAlternative[Validated]`, `OrbitalTargetedSearch[Validated]`
et `AstroSpectroSB1` — d'où le filtre.

**Volume attendu :** ~500 k–1 M solutions NSS two-body dans DR4 ; les filtres
ci-dessus devraient en garder quelques milliers. C'est volontairement large au
départ (c'est mon jeu de vérité-terrain).

---

## Requête B — le null réel (2 000 étoiles, sans orbite publiée)

```sql
SELECT gs.source_id,
       gs.ra, gs.dec,
       gs.phot_g_mean_mag,
       gs.parallax, gs.parallax_error,
       gs.astrometric_gof_al,
       gs.astrometric_chi2_al,
       gs.ruwe,
       f.has_epoch_astrometry,
       sa.astrometric_duplicate_source_id
FROM   gaiadr4.gaia_source            AS gs
JOIN   gaiadr4.all_source_flags       AS f  ON f.source_id  = gs.source_id
LEFT JOIN gaiadr4.all_source_astrometry AS sa ON sa.source_id = gs.source_id
WHERE  f.has_epoch_astrometry = 'true'
  -- cuts
  AND  gs.phot_g_mean_mag BETWEEN 11 AND 15
  AND  gs.astrometric_gof_al > 25           -- mauvais fit simple-etoile
  AND  gs.parallax_over_error > 5
  AND  gs.parallax > 0
  -- exclure les non-singulieres connues
  AND  gs.source_id NOT IN (SELECT source_id FROM gaiadr4.nss_two_body_orbit)
  AND  gs.source_id NOT IN (SELECT source_id FROM gaiadr4.nss_acceleration_astro)
  -- exclusion des duplicats connus (known issue DR4).
  -- ATTENTION: astrometric_duplicate_source_id vit dans all_source_astrometry,
  -- PAS dans gaia_source (verifie dans le data model).
  AND  (sa.astrometric_duplicate_source_id IS NULL)
ORDER BY gs.phot_g_mean_mag
-- LIMIT: a retirer pour le comptage exact, cf. etape 1 ci-dessous
```

**Justification de chaque cut :**
| cut | raison |
|---|---|
| `has_epoch_astrometry = 'true'` | sans astrométrie d'époque il n'y a rien à ajuster |
| `phot_g_mean_mag BETWEEN 11 AND 15` | bande 1 : au-delà de G=11 le bruit par époque est petit ; en dessous de G=15 il reste < ~1 mas. Les deux extrêmes (G<11 et G>15) sont réservés pour un lot 2 |
| `astrometric_gof_al > 25` | cible : étoiles dont l'ajustement simple-étoile est mauvais — donc susceptibles d'avoir un compagnon non modélisé |
| `parallax_over_error > 5` | évite les sources quasi-astrométriques (bruit de fond, galaxies) |
| NOT IN nss_* | test du null : aucun compagnon **publié** |
| `sa.astrometric_duplicate_source_id IS NULL` | les duplicats à < 120 mas ont un χ² de fit faussé (known issue DR4) |

**Noms de colonnes vérifiés un par un dans le data model GDR4** (je ne les ai pas
supposés) :

| colonne | table | présent ? |
|---|---|---|
| `phot_g_mean_mag` | gaia_source | ✅ |
| `astrometric_gof_al` | gaia_source | ✅ |
| `astrometric_chi2_al` | gaia_source | ✅ |
| `parallax_over_error` | gaia_source | ✅ |
| `parallax_error` | gaia_source | ✅ |
| `ruwe` | gaia_source | ✅ |
| `astrometric_excess_noise` | gaia_source | ✅ |
| `astrometric_params_solved` | — | ❌ **n'existe pas** (je l'avais supposé — retiré) |
| `astrometric_duplicate_source_id` | all_source_astrometry | ✅ (pas dans gaia_source) |
| `non_single_star` | all_source_flags | ✅ (pas dans gaia_source) |
| `has_epoch_astrometry` | all_source_flags | ✅ |

> Note DR3→DR4 : certains champs d'agrégat (`non_single_star`) ont migré de
> `gaia_source` vers `all_source_flags`, et les drapeaux par source vers
> `all_source_astrometry` / `all_source_flags`. Le réflexe « c'était dans
> gaia_source en DR3 » ne marche pas.

⚠️ **Piège DR4 à éviter** : ~3 M sources du pipeline non-singulier ont
`parallax` et `pmra/pmdec` **NULL** dans `gaia_source` (bug de génération, cf.
known issues). Si on ne les exclut pas, on croit à tort à un χ² de fit
catastrophique. Le `parallax > 0 AND parallax_over_error > 5` les élimine.

---

## Récupération des époques (DataLink)

### Étape 1 — compter avant de tirer
```sql
SELECT COUNT(*) FROM gaiadr4.gaia_source AS gs
JOIN gaiadr4.all_source_flags AS f ON f.source_id = gs.source_id
WHERE f.has_epoch_astrometry = 'true'
  AND gs.phot_g_mean_mag BETWEEN 11 AND 15
  AND gs.astrometric_gof_al > 25
```
Si le compte dépasse ~50 000, resserrer `astrometric_gof_al` avant de tirer.

### Étape 2 — Python (astroquery)
```python
from astroquery.gaia import Gaia
import astropy.units as u

# A) la liste des source_id
job = Gaia.launch_job(ADQL_QUERY_B + " LIMIT 2000")
ids = job.get_results()['source_id'].tolist()

# B) les epoques, par DataLink
#    retrieval_type = 'EPOCH_ASTROMETRY' (nom exact donne par le data model)
res = Gaia.load_data(ids=ids,
                     retrieval_type='EPOCH_ASTROMETRY',
                     data_release='Gaia DR4',      # a confirmer sur l'archive
                     format='votable',
                     verbose=True)
```

### Étape 3 — dans l'UI de l'archive (si le script coince)
1. Requête B, `LIMIT 2000`
2. cocher les lignes → **Download**
3. choisir le format VOTable, et le produit **epoch_astrometry**

### Volume
~70 transits × 10 CCD × ~3 colonnes utiles ≈ **500 octets/transit** →
~35 Mo pour 1 000 étoiles, ~70 Mo pour 2 000. Négligeable.

---

## Format des fichiers (vérifié identique à ce que j'utilise déjà)

Colonnes présentes, tableau de 10 par transit (CCD SM puis AF1–AF9 ; le 10ᵉ
élément est **nul** pour les transits de rangée 4) :

| colonne | portée | unité |
|---|---|---|
| `source_id` | par source | — |
| `transit_id` | par transit | — |
| `obs_time_tcb` | par CCD (10) | ns depuis JD 2455197.5 |
| `scan_pos_angle` | par CCD (10) | deg |
| `parallax_factor_al` | **par transit** (scalaire) | — |
| `centroid_pos_al` | par CCD (10) | mas |
| `centroid_pos_error_al` | par CCD (10) | mas |
| `used_by_agis_al` | par CCD (10) | bool |
| `agis_source_excess_noise` | **par source** (scalaire) | **mas** |
| `zeta` | par transit | deg |

Mon lecteur (`reallib.py`) lit déjà ce format exact depuis le fichier prerelease.
Il n'y a rien à adapter.

---

## Ce que je ferai dès réception (dans cet ordre)

1. **La première expérience que Claude a demandée** : tracer la distribution
   réelle de Δχ² sur les 2 000 étoiles et la comparer à mon null ; vérifier que
   le fitter retrouve les orbites NSS publiées de l'échantillon. Rapporter les
   deux **avant** toute chasse.
2. Geler le v2 seulement ensuite (item 6 de Claude : le seuil dépend de la
   recherche, donc recalibrer après chaque changement).
3. Alors seulement, la chasse.
