# gc-tail-finder

A pipeline that searches Gaia DR3 for the tidal tails of Milky Way globular clusters, labels
what it finds by its shape, and tests whether the tails point where theory predicts.

Part of the science-fair project *Tidal effects on globular clusters* by Ho Cheng-Ye and
Hsu Yu-Huan (Chiayi Senior High School). The full project, including the app, the rotation
(V/σ) study and the research notes, lives in a separate repository; this one holds only the
tail-finding pipeline.

## Version 3 (23 October 2026)

- **76 clusters, each searched as far out as it needs.** `plan_search_size.py` sets every
  field's radius to max(2°, 1.25 × 8.9 tidal radii, how far published tails reach), capped at
  10°. Tails are densest about 8.9 tidal radii from the cluster (Küpper et al. 2008, 2012).
  Four clusters where Gaia sees fewer than 50 stars inside the tidal radius were removed (AM 4,
  Pal 1, Pal 13, Whiting 1). Seventeen clusters named in tail papers were added. New fields
  holding more than 3 million stars were left out. The plan is `catalogs/field_plan_v3.csv`;
  the rules and the papers used are in `results/search_size/README.md`.
- **Cuts that follow the orbit.** Far from the cluster a tail star moves differently and sits
  at a different distance. Step 3 compares each star with the nearest point of the cluster's
  orbit and corrects the motion, parallax and magnitude cuts accordingly. The download's
  motion window was widened to match; where it is too narrow (six clusters that kept their old
  fields, and NGC 6144) the fixed cut is used.
- **The line and shape tests still look out to at most 5°.** Further out a tail has thinned or
  bent away from a straight line, so the extra sky only adds noise: Pal 5 gives 7.0σ out to
  4° but 2.0σ out to 9°. The rest of the field is used for the background, for the orbit cuts
  and for a separate outer-zone measurement.
- **No astropy needed.** `skymath.py` does the sky maths (coordinate frames, Gaia's HEALPix sky
  tiles, orbits in the MWPotential2014 Galaxy model) in numpy; `check_skymath.py` shows it
  reproduces astropy's numbers and Gaia's own tile numbers. Step 2 talks to the Gaia server
  with plain HTTP and splits any request that runs into the server's 20-second limit.

## How it works

1. **Collect the clusters** (`step1_build_master_table.py`). One table of all 165 Milky Way
   globular clusters with a known orbit, from the Baumgardt database and the Harris catalogue:
   distance, mean motion, tidal radius, orbit, and the direction of the orbit on the sky with
   the Sun's own motion removed. Output: `catalogs/master_clusters.csv` (included).

2. **Plan the fields** (`plan_search_size.py`, see above). Re-running it needs
   `results/_v1_63/` and `results/literature.json` from the main repository; its output is
   included here.

3. **Download the stars** (`step2_query_gaia_fields.py --v3`). For each cluster, every Gaia DR3
   star in its circle that moves roughly like the cluster and is brighter than G = 20.5. The
   queries ask the GAVO mirror of Gaia DR3 for whole HEALPix sky tiles
   (`source_id BETWEEN ...`), which is about 20 times faster than a circle query. The 70
   version-3 fields hold about 40 million stars (3 GB) and are not included; the script
   downloads them again (about 5 hours) into `~/GaiaData/fields_v3`.

4. **Search for tails** (`step3_tail_search.py`). For each cluster:
   - keep stars with a good measurement (RUWE < 1.4, clean colour, G < 20.0), the right
     distance (parallax), the right motion (proper-motion χ² < 6, allowing for each star's error
     and the cluster's internal speed spread) and the cluster's colour–brightness sequence,
     all measured against the orbit at the star's position;
   - count the surviving stars on a sky map and subtract a smooth background fitted to the
     outer field;
   - hide the cluster itself, neighbouring clusters and the Magellanic Clouds;
   - measure the shape of the extra stars and give the cluster one label (below).

5. **Fake-tail test** (`step3b_injection_test.py`). Plants artificial tails of known size in
   each real field to find the smallest tail the search can detect.

6. **Population tests** (`step3c_population_tests.py`). Do the tails point along the orbit,
   or towards the Galactic Centre, more often than chance? Is there an S-shape?

7. **Figures** (`make_tail_figures.py`). One map per cluster (`figures/maps/`) and the
   step-by-step method pictures (`figures/method/`).

Side studies: `study_orbit_following.py` compares the old and new search for any cluster;
`study_starstream_trace.py` follows every tail star published by StarStream (Chen et al.
2025) through our cuts and records which step removes it.

## Shape labels

Every cluster gets exactly one label from a fixed rule, with no tuning per cluster:

| Label | Rule |
|---|---|
| S-shaped tail | a two-sided tail whose inner part (1.5–4 tidal radii) is turned at least 30° from its outer part |
| Two-sided tail | extra stars lined up through the cluster (3σ), with each arm at least 2σ in a strip one tidal radius wide |
| One-sided tail | extra stars in a strip on one side only (3σ) |
| Round halo | extra stars just outside the cluster (1–3 tidal radii, 3σ) with no direction |
| Patchy | significant extra stars without either pattern |
| Nothing visible | no significant extra stars |

**Warnings.** For every cluster the same search is repeated on 8 "fake clusters": the same sky
and the same cuts, but a proper motion shifted by 1.3 mas/yr, so they cannot contain the
cluster's tail. They do not change the label. When a fake cluster shows the same shape, the
cluster gets a warning, because dust lanes or Gaia's scanning stripes may be producing it.
Clusters inside the Sagittarius dwarf galaxy (Arp 2, Ter 7, Ter 8) are also flagged.

## Results (version 3, 76 clusters)

A * marks a warning.

| Shape | Clusters |
|---|---|
| S-shaped tail | 4: NGC 5904 (M5)\*, NGC 6144\*, NGC 6171\*, NGC 6535\* |
| Two-sided tail | 15: Pal 5, NGC 5466, NGC 7099 (M30), NGC 362, NGC 288, NGC 2298, NGC 3201, NGC 6341 (M92), NGC 6397, NGC 1851, NGC 6093\*, NGC 6121\*, NGC 6139\*, NGC 6366\*, ESO 452-SC11\* |
| One-sided tail | 10: NGC 5139 (ω Cen), NGC 7089 (M2), NGC 5286, NGC 6656, NGC 7078\*, NGC 6266\*, NGC 6273\*, NGC 6304\*, NGC 6355\*, NGC 6541\* |
| Round halo | 10 |
| Patchy | 8 |
| Nothing visible | 29 |

Seven of the 12 clusters with well-established published tails now show one (three did in the
first version). With the orbit cuts the search keeps a median 65% of StarStream's published
tail stars, against 50% before (M30: 29% → 80%; M2: 33% → 73%). Many of the new tails sit in
crowded fields towards the bulge and carry a warning. Per-cluster numbers are in
`results/tail_summary.csv` and `results/tails/<cluster>.json`.

## Filtered stars (for your own analyses)

`data/filtered_stars_v3/` holds, for each of the 76 clusters, every star that passed step 3's
cuts: 1.43 million stars in total, about 100 MB. `<cluster>_filtered.csv.gz` has the Gaia
columns plus each star's offset from the cluster centre, its distance in tidal radii, its
direction, its zone (inside the tidal radius, halo ring, tail zone, outer), the orbit's
expected motion and distance at that position, and `bg_density`, the number of field stars
per square degree the fitted background expects there. `clusters.csv` has one row per
cluster, and `README.txt` explains every column. Outside the tidal radius most of these stars
are field stars that pass the same cuts; subtract `bg_density` to see a tail or a halo.
Made by `export_filtered_stars.py` in the main repository.

## Running it

```
pip install -r requirements.txt
python check_skymath.py                    # the numpy sky maths agrees with astropy and Gaia
python step2_query_gaia_fields.py --v3     # downloads the fields (~5 hours; safe to stop and restart)
python step3_tail_search.py                # all fields (~3 minutes); or name clusters: Pal5 NGC5466
python step3b_injection_test.py            # fake-tail detection limits (a few minutes)
python step3c_population_tests.py          # direction tests (seconds)
python make_tail_figures.py                # maps and figures (~1 minute)
```

`python step3_tail_search.py --no-drift` switches the orbit cuts off; `--v1` searches the
first version's 63 fields instead (they need the old `gaia_fields/` folder).

## Things learned the hard way

- Compare tails with the orbit direction **after removing the Sun's motion**. The raw motion
  on the sky gives no alignment at all.
- **Mask neighbouring clusters.** M53 produced a fake 41σ "tail" next to NGC 5053 before it
  was masked. Masks must never cover the target itself (the SMC mask once hid NGC 362).
- **Fit the background once.** Repeatedly trimming the background inflated the significance.
- **A cut that follows the orbit needs a wide enough download.** Shifting the motion cut
  towards stars that were never downloaded removes stars from the fake clusters first and
  makes real signals look better than they are.
- **Bigger is not always better.** A straight-line test over a 10° circle is weaker than
  over 5°, because tails thin out and bend.
- The search sees only the brighter, nearer part of a tail. Published tails found with deeper
  photometry or orbit-based methods (Grillmair 2022 for M2, StarStream) are often longer and
  fainter than anything visible here.

## Data sources

Gaia DR3 (ESA; queried through the GAVO mirror), Baumgardt's globular cluster database,
Harris (2010), StarStream (Chen et al. 2025), the galstreams track library (Mateu 2023), and
the tail surveys listed in `catalogs/lit_tail_surveys.csv`.
