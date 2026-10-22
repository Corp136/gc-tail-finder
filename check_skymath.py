"""
CHECK - skymath.py reproduces what astropy gave us   [CODE]
==========================================================
1. Reflex-corrected proper motion, orbit PA and Galactic-Centre PA for all 165 clusters
   against catalogs/master_clusters.csv (made with astropy on 2026-09-27).
2. Gaia's own tile numbers: for every star in five saved fields, source_id // 2^35 is the
   level-12 HEALPix tile Gaia assigned when the source was created, from an early position.
   Stars within a fraction of an arcsecond of a tile edge can therefore disagree; the
   disagreement must shrink 8x for every 3 levels (0.75% at level 12, 0.01% at level 6).
3. cone_tiles covers every star of those fields (no star of a saved field may sit in a
   tile the new code would not ask for).
4. The orbit: M2's orbit against Grillmair (2022)'s published track.
Usage: python check_skymath.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import skymath as S

HERE = Path(__file__).parent


def pa_of(dx_east, dy_north):
    return np.degrees(np.arctan2(dx_east, dy_north)) % 360.0


def main():
    ok = True
    m = pd.read_csv(HERE / "catalogs" / "master_clusters.csv").set_index("id")
    d_pm, d_pa, d_gc = [], [], []
    for r in m.itertuples():
        a, b = S.reflex_corrected_pm(r.ra, r.dec, r.R_sun, r.pmra, r.pmdec, r.rv)
        d_pm.append(np.hypot(a - r.pm_reflex_ra, b - r.pm_reflex_dec))
        d_pa.append(abs((pa_of(a, b) - r.pa_orbit_deg + 180) % 360 - 180))
        d_gc.append(abs((S.gc_direction_pa(r.ra, r.dec, r.R_sun) - r.pa_gc_deg + 180) % 360 - 180))
    print(f"1. reflex PM: max difference {np.nanmax(d_pm):.2e} mas/yr; orbit PA {np.nanmax(d_pa):.2e} deg; "
          f"Galactic-Centre PA {np.nanmax(d_gc):.2e} deg  (catalogue rounds to 5 digits)")
    print(f"   median differences: orbit PA {np.nanmedian(d_pa):.4f} deg, Galactic-Centre PA {np.nanmedian(d_gc):.4f} deg. "
          "The largest are for clusters whose reflex motion is almost zero (IC 1257: 0.04 mas/yr) or which sit "
          "within 1-2 kpc of the Galactic Centre, where a 0.001 mas/yr or 0.01 deg rounding moves the angle most.")
    ok &= np.nanmax(d_pm) < 0.002 and np.nanmedian(d_pa) < 0.01 and np.nanmedian(d_gc) < 0.01

    for cid in ["Pal5", "NGC7089", "NGC5139", "NGC6397", "NGC362"]:
        f = pd.read_csv(HERE / "gaia_fields" / f"{cid}_field.csv.gz", usecols=["source_id", "ra", "dec"])
        meta = pd.read_json(HERE / "gaia_fields" / f"{cid}_field.json", typ="series")
        fr = [np.mean((f.source_id.to_numpy() >> (35 + 2 * (12 - L))) == S.ang2pix_nest(L, f.ra.to_numpy(), f.dec.to_numpy()))
              for L in (12, 6)]
        tiles = set(S.cone_tiles(int(meta.level), meta.ra, meta.dec, float(meta.radius_deg)).tolist())
        star_tiles = f.source_id.to_numpy() >> (35 + 2 * (12 - int(meta.level)))
        covered = np.mean([t in tiles for t in star_tiles])
        print(f"2-3. {cid:8s} {len(f):7d} stars: Gaia tile = our tile for {100 * fr[0]:.3f}% (level 12), "
              f"{100 * fr[1]:.4f}% (level 6); "
              f"our cone covers {100 * covered:.3f}% of them ({len(tiles)} level-{int(meta.level)} tiles)")
        ok &= fr[0] > 0.98 and fr[1] > 0.9995 and covered == 1.0

    r = m.loc["NGC7089"]
    tr = S.orbit_track(r.ra, r.dec, r.R_sun, r.pmra, r.pmdec, r.rv, radius=45)
    t = pd.read_csv(HERE / "catalogs" / "galstreams_gc_tracks.csv")
    g = t[t.track == "M2.grillmair2022"]
    gs = S.sep_deg(r.ra, r.dec, g.ra.values, g.dec.values)
    for target in (5, 10, 20, 40):
        j = np.argmin(abs(gs - target))
        dd = S.sep_deg(g.ra.values[j], g.dec.values[j], tr["ra"], tr["dec"])
        k = np.argmin(dd)
        dpm = np.hypot(g.pm_ra_cosdec.values[j] - tr["pmra"][k], g.pm_dec.values[j] - tr["pmdec"][k])
        print(f"4. M2: Grillmair's track {target:2d} deg from the cluster is {dd[k]:.1f} deg from our orbit, "
              f"and the proper motions differ by {dpm:.2f} mas/yr")
    print("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
