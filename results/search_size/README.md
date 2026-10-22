# Ideal search size for every cluster the literature mentions (plan, 2026-10-22)

`python plan_search_size.py` writes `plan.csv`, with one row per cluster. Nothing has been
downloaded or changed yet.

## Sources added in this round

| Paper | Data | What it gives us |
|---|---|---|
| Sollima 2020, MNRAS 495, 2222 (arXiv:2004.13754) | Gaia DR2, 5° fields, 18 clusters | tails in NGC 288, 2298, 5139, 5904, 6341, 6362, 7099; none in 11 others |
| Piatti & Carballo-Bello 2020, A&A 637, L2 (arXiv:2004.11747) | compilation of 53 clusters | which clusters have been examined (groups readable only for 3) |
| Zhang, Mackey & Da Costa 2022, MNRAS 513, 3136 | DECam, 9 outer-halo clusters | no tails; envelopes around NGC 1904 and NGC 6981 |
| Kuzma et al. 2025 (arXiv:2507.05590) | Pristine-Gaia synthetic photometry, 5° fields, 30 clusters | new tentative tails in NGC 6205, 6218, 6752, 6934 |
| Wang et al. 2026 (arXiv:2601.01110) | DESI Legacy Surveys to g = 24, 28 clusters | tails / envelope / none for every cluster |
| galstreams (Mateu 2023), 57 published tail tracks | Ibata 2021/2024, Grillmair 2019/2022, Jensen 2021, Yang 2023, Palau 2019/2021, Thomas 2020, Sollima 2020, Myeong 2017 and others | where each published tail lies on the sky, and its proper motion |

These sit alongside StarStream (34 high- and 53 low-quality streams) and our earlier sweep
(130 papers). The per-cluster results are in `catalogs/lit_tail_surveys.csv`, and a compact copy
of the tracks is in `catalogs/galstreams_gc_tracks.csv`.

## Rule

- **R_phys = 1.25 × 8.9 tidal radii.** Tails are densest at the first epicyclic overdensities,
  8.9 tidal radii from the cluster (Küpper et al. 2008, 2012).
- **R_lit:** how far published tails reach from the cluster, taken from tracks that start near it.
- **R_ideal = max(2°, R_phys, R_lit)**, capped at 10°. The cap is StarStream's search cone.
  Beyond it a tail bends away from a straight line and its motion drifts, so it can only be
  followed along a strip.
- **Motion window:** ±(2 + drift) mas/yr. The drift is the change in the orbit's proper motion
  within R_ideal, from an orbit in the MWPotential2014 Galaxy model. For M2 this orbit matches
  Grillmair's published track to about 0.2 mas/yr at 10°.
- **Too little data:** fewer than 50 cluster stars visible in Gaia inside the tidal radius after
  our cuts. With fewer, even a tail as rich as Pal 5's (about 0.7 of the cluster's own stars)
  would hold fewer than 35 stars. This is measured for the 63 searched clusters. For the others
  it is predicted from mass, distance and dust, calibrated on the 63 (scatter 0.30 dex).

## Result

- **Remove (too little data):** AM 4 (1 visible member), Whiting 1 (16), Pal 13 (34), Pal 1 (36).
  Deep surveys report tails for Whiting 1, Pal 13 and Pal 1, but Gaia sees too few of their stars.
- **Not added (too little data):** Crater, Eridanus, IC 1257, Liller 1, Pal 3, Pal 4, Pal 14,
  Pal 15. **Not added (dust):** NGC 6440. Terzan 5 is not in our 165-cluster catalogue.
- **Add (light fields):** 22 clusters, listed in the console output and in `plan.csv`.
- **Add (heavy fields, more than 3 million stars each):** BH 140, FSR 1758, NGC 4372, 4833, 5927,
  6441, 6544, 6553, 6626, 6760.
- **Grow:** 36 searched clusters. **Shrink (no download needed):** 16.
- **Published tails beyond 10°:** NGC 288, 1261, 1851, 2808, 3201, 4590, 5139, 5272, 5466, 5904,
  6341, 6397, 7089, Pal 5. These would need a strip along the track.
- 45 of 92 clusters have an orbit proper-motion drift above 1 mas/yr within R_ideal. Our motion
  cut assumes the tail moves like the cluster, so it would need a drift correction.

## Download estimate

| Option | Clusters | New stars | Disk | Download at 2000 stars/s |
|---|---|---|---|---|
| Everything | 92 | 324 M | 23 GB | about 45 h |
| Practical: no heavy new fields; heavy searched fields stay at today's size | 81 | 41 M | 3 GB | about 6 h |

Fields would go to `~/GaiaData`, outside OneDrive.
