"""
STEP 3c - Tests on the WHOLE sample of tail measurements   [CODE]
=================================================================
Plain idea: one faint tail can't be told apart from noise, but many
faint signals together can. If most clusters' weak "tail axes" point
along their orbits much more often than random chance allows, that
proves real (sub-threshold) tails are being picked up, even though
few pass the one-cluster-at-a-time test.

Tests:
 1. ALIGNMENT: angle between measured axis and the orbit (Sun's motion
    removed). For a random direction, the angle is spread evenly over
    0-90 deg (mean 45 deg, 1/3 of cases below 30 deg). We compare against
    that, and against the two alternative references (raw PM = the July
    pilot's choice, and the direction to the Galactic Centre).
 2. S-SHAPE: inner zone (1.5-4 r_t) closer to the Galactic-Centre
    direction than the outer zone, and outer zone closer to the orbit?
 3. OUTSIDE CHECK: our verdicts vs StarStream's (Chen+2025) - an
    independent Gaia DR3 stream search.
 4. WHAT PREDICTS A SIGNAL? Our alignment/extra-tidal strength vs
    mass lost, pericentre, tidal filling, distance, measured mass-loss.

Output: results/population_tests.json (+ printed summary)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).parent
RES = HERE / "results"
RNG = np.random.default_rng(7)


def angle_test(a, label):
    a = np.asarray([x for x in a if x is not None and np.isfinite(x)], float)
    n = len(a)
    if n < 4:
        return dict(ref=label, n=n)
    below30 = int((a < 30).sum())
    binom = stats.binomtest(below30, n, 1 / 3, alternative="greater")
    ks = stats.kstest(a / 90.0, "uniform")
    # mean-angle test by simulation (uniform 0-90)
    sims = RNG.uniform(0, 90, size=(20000, n)).mean(axis=1)
    p_mean = float((sims <= a.mean()).mean())
    return dict(ref=label, n=n, mean_angle=round(float(a.mean()), 1), median_angle=round(float(np.median(a)), 1),
                n_below_30=below30, frac_below_30=round(below30 / n, 3), p_binomial_below30=float(f"{binom.pvalue:.3g}"),
                p_mean_smaller_than_random=float(f"{p_mean:.3g}"), p_ks_uniform=float(f"{ks.pvalue:.3g}"))


def main():
    s = pd.read_csv(RES / "tail_summary.csv")
    m = pd.read_csv(HERE / "catalogs" / "master_clusters.csv")
    s = s.merge(m[["id", "mass_lost_frac", "R_peri", "filling", "mdot_frac_per_gyr", "starstream",
                   "own24", "calibrator", "mass", "ecc"]], left_on="cluster", right_on="id", how="left")
    usable = ~s["verdict"].str.startswith("unreliable")
    out = {}

    # 1. alignment, at several signal thresholds
    out["alignment"] = {}
    for thr in [0.0, 1.5, 2.0, 3.0]:
        sel = s[usable & (s["tail_sig"] >= thr)]
        out["alignment"][f"tail_sig>={thr}"] = [
            angle_test(sel["dpa_orbit_all"], "orbit (Sun's motion removed)"),
            angle_test(sel["dpa_helio_all"], "raw proper motion (July pilot)"),
            angle_test([axis_gc(r) for r in sel.itertuples()], "direction to Galactic Centre"),
        ]

    # 1b. SYSTEMATICS CHECK: the 8 fake-PM control samples share every
    # instrument/dust/density pattern but contain no tail. If their axes
    # ALSO point at the Galactic Centre, the alignment above is a background
    # artefact, not tails.
    ctrl_gc, ctrl_orb = [], []
    for r in s[usable].itertuples():
        f = RES / "tails" / f"{r.cluster}.json"
        if not f.exists():
            continue
        z = json.loads(f.read_text(encoding="utf-8")).get("zones", {}).get("all", {})
        for pa_c, sg in zip(z.get("control_pa") or [], z.get("control_sig") or []):
            if pa_c is None:
                continue
            for ref, lst in ((r.pa_gc, ctrl_gc), (r.pa_orbit, ctrl_orb)):
                d = abs((pa_c - ref) % 180.0); lst.append(min(d, 180 - d))
    out["controls_alignment"] = [angle_test(ctrl_orb, "CONTROLS vs orbit"),
                                 angle_test(ctrl_gc, "CONTROLS vs Galactic Centre")]

    # 1c. FAIR TEST: each cluster against ITS OWN controls (same field, same
    # background pattern). Paired: real angle minus the median control angle.
    # Negative = the real sample points closer to the reference than its
    # tail-free controls do.
    pairs = {"orbit": [], "gc": []}
    per = []
    for r in s[usable].itertuples():
        f = RES / "tails" / f"{r.cluster}.json"
        if not f.exists() or r.tail_pa_all is None or not np.isfinite(r.tail_pa_all):
            continue
        z = json.loads(f.read_text(encoding="utf-8")).get("zones", {}).get("all", {})
        cpa = [c for c in (z.get("control_pa") or []) if c is not None]
        if len(cpa) < 4:
            continue
        rec = dict(cluster=r.cluster)
        for key, ref in (("orbit", r.pa_orbit), ("gc", r.pa_gc)):
            ax = lambda a: min(abs((a - ref) % 180.0), 180 - abs((a - ref) % 180.0))
            real, ctrl = ax(r.tail_pa_all), float(np.median([ax(c) for c in cpa]))
            pairs[key].append(real - ctrl); rec[key] = round(real - ctrl, 1)
        per.append(rec)
    out["paired_vs_controls"] = {}
    for key, v in pairs.items():
        v = np.array(v)
        if len(v) >= 6:
            w = stats.wilcoxon(v, alternative="less")
            out["paired_vs_controls"][key] = dict(n=int(len(v)), median_diff_deg=round(float(np.median(v)), 1),
                                                   frac_real_closer=round(float((v < 0).mean()), 3),
                                                   p_wilcoxon=float(f"{w.pvalue:.3g}"))
    # how similar are the two reference directions themselves?
    sep = [min(abs((a - b) % 180.0), 180 - abs((a - b) % 180.0))
           for a, b in zip(s[usable]["pa_orbit"], s[usable]["pa_gc"]) if np.isfinite(a) and np.isfinite(b)]
    out["orbit_vs_gc_directions"] = angle_test(sep, "orbit direction vs Galactic-Centre direction")
    print("paired:", out["paired_vs_controls"])
    print("orbit vs GC dirs:", out["orbit_vs_gc_directions"])
    print("controls:", out["controls_alignment"])

    # 2. S-shape (inner vs outer zone), clusters with a real inner+outer measurement
    sel = s[usable & s["tail_sig_inner"].notna() & s["tail_sig_outer"].notna() & (s["tail_sig"] >= 1.5)]
    if len(sel) >= 4:
        gi = sel["dpa_gc_inner"].astype(float); oi = sel["dpa_orbit_inner"].astype(float)
        oo = sel["dpa_orbit_outer"].astype(float)
        w = stats.wilcoxon(gi, oi, alternative="less") if len(sel) >= 6 else None
        out["s_shape"] = dict(n=int(len(sel)), clusters=sel["cluster"].tolist(),
                              inner_vs_gc_median=round(float(gi.median()), 1),
                              inner_vs_orbit_median=round(float(oi.median()), 1),
                              outer_vs_orbit_median=round(float(oo.median()), 1),
                              p_inner_closer_to_gc_than_orbit=None if w is None else float(f"{w.pvalue:.3g}"))

    # 3. comparison with StarStream
    s["ours"] = np.where(s["verdict"] == "tail", "tail",
                         np.where(s["verdict"] == "extra-tidal excess", "excess",
                                  np.where(s["verdict"].str.startswith("unreliable"), "unreliable", "none")))
    ct = pd.crosstab(s["ours"], s["starstream"].fillna("not in StarStream"))
    out["vs_starstream"] = json.loads(ct.to_json())

    # 4. predictors of signal strength (rank correlations over usable clusters)
    out["predictors"] = {}
    for y in ["tail_sig", "xt_sig"]:
        out["predictors"][y] = {}
        for x in ["mass_lost_frac", "R_peri", "filling", "R_sun", "mdot_frac_per_gyr", "mass", "ecc"]:
            d = s[usable][[x, y]].dropna()
            if len(d) >= 6:
                r, p = stats.spearmanr(d[x], d[y])
                out["predictors"][y][x] = dict(n=int(len(d)), rho=round(float(r), 3), p=float(f"{p:.3g}"))

    (RES / "population_tests.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["alignment"], indent=1))
    print("S-shape:", out.get("s_shape"))
    print("vs StarStream:\n", ct)
    print(json.dumps(out["predictors"], indent=1))


def axis_gc(r):
    if r.tail_pa_all is None or not np.isfinite(r.tail_pa_all):
        return None
    d = abs((r.tail_pa_all - r.pa_gc) % 180.0)
    return min(d, 180 - d)


if __name__ == "__main__":
    main()
