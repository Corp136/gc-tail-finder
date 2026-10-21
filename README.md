# gc-tail-finder

A pipeline that searches Gaia DR3 for the tidal tails of Milky Way globular clusters, labels
what it finds by its shape, and tests whether the tails point where theory predicts.

Part of the science-fair project *Tidal effects on globular clusters* by Ho Cheng-Ye and
Hsu Yu-Huan (Chiayi Senior High School). The full project, including the app, the rotation
(V/σ) study and the research notes, lives in a separate repository; this one holds only the
tail-finding pipeline.

## How it works

1. **Collect the clusters** (`step1_build_master_table.py`). One table of all 165 Milky Way
   globular clusters with a known orbit, from the Baumgardt database and the Harris catalogue:
   distance, mean motion, tidal radius, orbit, and the direction of the orbit on the sky with
   the Sun's own motion removed. Output: `catalogs/master_clusters.csv` (already included).

2. **Download the stars** (`step2_query_gaia_fields.py`). For each cluster, every Gaia DR3
   star in a wide circle (2–8°) that moves roughly like the cluster and is brighter than
   G = 20.5. Queries go to the GAVO mirror of Gaia DR3 and ask for whole HEALPix sky tiles
   (`source_id BETWEEN ...`), which is about 20 times faster than a circle query. The 63 fields
   used so far total about 525 MB and are not included here; the script downloads them again.

3. **Search for tails** (`step3_tail_search.py`). For each cluster:
   - keep stars with a good measurement (RUWE < 1.4, clean colour, G < 20.0), the cluster's
     distance (parallax), the cluster's motion (proper-motion χ² < 6, allowing for each star's
     error and the cluster's internal speed spread) and the cluster's colour–brightness sequence;
   - count the surviving stars on a sky map and subtract a smooth background fitted to the
     outer field;
   - hide the cluster itself, neighbouring clusters and the Magellanic Clouds;
   - measure the shape of the extra stars and give the cluster one label (below).

4. **Fake-tail test** (`step3b_injection_test.py`). Plants artificial tails of known size in
   each real field to find the smallest tail the search can detect.

5. **Population tests** (`step3c_population_tests.py`). Do the tails point along the orbit,
   or towards the Galactic Centre, more often than chance? Is there an S-shape?

6. **Figures** (`make_tail_figures.py`). One map per cluster (`figures/maps/`), thumbnails,
   evidence strips and the step-by-step method pictures (`figures/method/`).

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
Clusters inside the Sagittarius dwarf galaxy (Arp 2, Ter 7, Ter 8, M54) are also flagged.

## Results so far (63 clusters)

| Shape | Clusters |
|---|---|
| S-shaped tail | 1 |
| Two-sided tail | 5 (Pal 5, M30, NGC 362, NGC 6397, NGC 6093 with a warning) |
| One-sided tail | 4 (ω Cen, NGC 6266 with a warning, Arp 2 and Ter 8 in the Sgr dwarf) |
| Round halo | 12 |
| Patchy | 7 |
| Nothing visible | 34 |

11 clusters carry a warning. Per-cluster numbers are in `results/tail_summary.csv` (column
`shape`, `shape_reason`, `shape_warning`) and `results/tails/<cluster>.json`. The median
detection limit from the fake-tail test is about 5 % of a cluster's member stars.

## Running it

```
pip install -r requirements.txt
python step2_query_gaia_fields.py          # downloads the fields (a few hours; safe to stop and restart)
python step3_tail_search.py                # all fields (~15 minutes); or name clusters: Pal5 NGC5466
python step3b_injection_test.py            # fake-tail detection limits (~40 minutes)
python step3c_population_tests.py          # direction tests (seconds)
python make_tail_figures.py                # maps and figures (~5 minutes)
```

`python step3_tail_search.py --verdicts-only` re-applies the labelling rules to saved results
without recomputing anything.

## Things learned the hard way

- Compare tails with the orbit direction **after removing the Sun's motion**. The raw motion
  on the sky gives no alignment at all.
- **Mask neighbouring clusters.** M53 produced a fake 41σ "tail" next to NGC 5053 before it
  was masked. Masks must never cover the target itself (the SMC mask once hid NGC 362).
- **Fit the background once.** Repeatedly trimming the background inflated the significance.
- The search sees only the brighter, nearer part of a tail. Published tails found with deeper
  photometry or orbit-based methods (for example STREAMFINDER and StarStream) are often longer
  and fainter than anything visible here.

## Data sources

Gaia DR3 (ESA; queried through the GAVO mirror), Baumgardt's globular cluster database,
Harris (2010), and the StarStream catalogue (Chen et al. 2025) for comparison.
