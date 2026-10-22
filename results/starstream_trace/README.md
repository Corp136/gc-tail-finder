# Side study: M2's published tail, and StarStream's stars in our search

Run 2026-10-22 with `python study_starstream_trace.py`. Started from a question about NGC 7089 (M2):
Grillmair (2022, ApJ, arXiv:2203.04425) reports a 45°-long trailing tail, and StarStream
(Chen et al. 2025) lists M2 as a high-quality stream with 814 stars, while our search labels M2
"nothing visible".

## Published M2 tail

| Source | Data | What was found |
|---|---|---|
| Grillmair 2022 | Gaia EDR3, 18.3 < G < 20, matched filter whose motion changes along the predicted orbit (with the LMC), 0.3° smoothing | trailing tail ≈45° long to the south-west, FWHM ≈0.7°; leading tail 28–37° away, "much less certain"; region within 0.6° excluded |
| Ibata et al. 2021 (STREAMFINDER) | Gaia EDR3 | tail pieces 8° and 13° from the cluster |
| StarStream 2025 | Gaia DR3, G < 20, 10° circle | 814 stars with probability > 0.5 ("high quality") |
| Kuzma et al. 2016 | deep DECam photometry | an extended envelope out to nearly 2° |

## M2, step by step

| Step | StarStream stars left | Removed |
|---|---|---|
| all 814 | 814 | |
| inside our 4° circle | 339 | 475 (58%) lie 4–10° away |
| in our download (motion window ±2 mas/yr, G < 20.5) | 337 | 2 by the motion window, 0 missing |
| quality (RUWE, colour excess, G < 20) | 335 | 2 |
| parallax | 332 | 3 |
| proper motion (chi2 < 6) | 287 | 45 |
| colour–magnitude ridge | 269 | 18 |

The cluster's inputs agree with Grillmair's (distance 11.69 vs 11.693 kpc; motion 3.445, −2.177
vs 3.435, −2.159 mas/yr; the orbit axis at 69° matches the start of his tail at roughly 80°).
The background model is not the cause either: a flat, a tilted and our curved background all give a
line strength of about 1σ.

Inside our field there are only +18 extra stars in a strip along the orbit (1.6σ; strip half-width
0.54°, 0.8–3.6° from the cluster, compared ring by ring with the rest of the field). StarStream's
stars pile up in the same strip by +51, which is about 3σ more than the total star count allows.
Part of StarStream's near-cluster M2 list are therefore ordinary field stars that lie on the
predicted path. The paper itself gives a median purity of 59%.

**Conclusion for M2:** no contradiction in the data. Almost all of the published tail lies outside
our 4° circle, and the part inside it is too sparse to stand out at G < 20. Our wording overstates
the result: "nothing visible" and "a tail holding more than ~3.6% of its visible stars would have
shown up" refer only to a thin straight tail inside 4° (the planted tails were 0.27° wide).

## All 32 clusters shared with StarStream (`summary.csv`)

`strip_excess` is extra stars of ours along the orbit; `strip_starstream_pileup` is how many more
StarStream stars sit in the strip than elsewhere at the same distance; `strip_controls_max_sig`
is the largest value among the 8 fake clusters.

- **They agree, and it is a real excess:** Pal 5 (+89, 9.0σ), NGC 5466 (+18, 5.3σ), NGC 5904 / M5
  (+26, 5.1σ), NGC 362 (+33, 3.2σ), Whiting 1 (+38, 3.0σ), NGC 1261 (+24, 2.5σ).
- **StarStream piles up far more than the counts allow:** M15 (+127 vs +8), Pal 1 (+181 vs −11),
  NGC 5897 (+67 vs −11), M13 (+63 vs −11), Pal 12 (+44 vs +1), M2 (+51 vs +18). Their tails may
  still be real further out; inside our fields, their lists are mostly field stars.

## What our method missed

NGC 5466 and M5 have 5σ excesses along the orbit, quiet fake clusters, matching StarStream stars
and long published tails, yet our shape rule calls them "round halo". In both, one arm is strong
(4.2σ and 4.8σ) and the other weak (1.2σ and 1.3σ). That fails "two-sided", and the one-sided test
(m=1 over the whole ring) is too diluted to reach 3σ, so the rule falls through to "round halo".
The official labels have not been changed.
