"""
SIDE STUDY - what the bigger fields and the orbit-following cuts change   [CODE]
==============================================================================
For each cluster, step 3 is run three ways (results go to results/orbit_following/, the
official results are not touched):

  v1           today's field (gaia_fields/), motion cut centred on the cluster's own motion
  v3 fixed     the ideal-size field, motion cut still centred on the cluster's motion
  v3 orbit     the ideal-size field, cuts following the orbit (the new step-3 default)

and, where StarStream published tail stars, counts how many of them each version keeps
(a direct test of whether the orbit-following cut keeps real tail stars far out).

Writes results/orbit_following/comparison.csv
Usage:  python study_orbit_following.py Pal5 NGC7089 NGC5466 NGC5904
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import step3_tail_search as T

HERE = Path(__file__).parent
OUT = HERE / "results" / "orbit_following"
OUT.mkdir(parents=True, exist_ok=True)


def starstream_kept(cid, P):
    """How many StarStream tail stars (probability > 0.5) are among our candidates."""
    try:
        from study_starstream_trace import read_starstream
        ss = read_starstream(HERE / "catalogs" / "starstream_starstream_gaia_dr3_high_quality.hdf5").get(cid)
    except Exception:
        return None, None
    if ss is None:
        return None, None
    raw = pd.read_csv(T.field_file(cid, "_field.csv.gz"), usecols=["source_id"])
    ids = set(raw.loc[P["cand"].index, "source_id"]) if len(P["cand"]) else set()
    x, y = T.gnomonic(ss["ra"].to_numpy(), ss["dec"].to_numpy(), P_row[cid].ra, P_row[cid].dec)
    beyond = np.hypot(x, y) > 1.5 * P["rt"]
    inside = np.hypot(x, y) < P["R"]
    keep = ss["source_id"].isin(ids).to_numpy()
    return int((keep & beyond).sum()), int((inside & beyond).sum())


P_row = {}


def run(cid, master, version, drift):
    row = master.loc[cid].rename(cid)
    P_row[cid] = row
    old = (T._V3, T.DRIFT, T.OUT)
    T._V3 = None if version == "v1" else old[0]
    T.DRIFT = drift
    T.OUT = OUT / f"{version}_{'orbit' if drift else 'fixed'}"
    try:
        r = T.analyze(cid, row, make_plots=False, master_all=master)
        P = T.prepare(cid, row, master)
        kept, avail = starstream_kept(cid, P)
    finally:
        T._V3, T.DRIFT, T.OUT = old
    return dict(cluster=cid, version=f"{version} {'orbit' if drift else 'fixed'}", radius=r["field_radius_deg"],
                n_candidates=r["n_candidates"], tail_sig=r["tail_sig"], xt_sig=r["xt_sig"], shape=r["shape"],
                warning=bool(r["shape_warning"]), pm_drift=r["orbit_following"]["max_pm_drift"],
                starstream_kept_beyond_1p5rt=kept, starstream_in_field_beyond_1p5rt=avail)


def main():
    master = pd.read_csv(HERE / "catalogs" / "master_clusters.csv").set_index("id")
    rows = []
    for cid in [a for a in sys.argv[1:] if not a.startswith("--")]:
        for version, drift in (("v1", False), ("v3", False), ("v3", True)):
            if version == "v3" and not T.field_file(cid, "_field.csv.gz").exists():
                continue
            rows.append(run(cid, master, version, drift))
            print(rows[-1], flush=True)
    d = pd.DataFrame(rows)
    f = OUT / "comparison.csv"
    if f.exists():
        d = pd.concat([pd.read_csv(f), d]).drop_duplicates(["cluster", "version"], keep="last")
    d.to_csv(f, index=False)
    pd.set_option("display.width", 220)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
