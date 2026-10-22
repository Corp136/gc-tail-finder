"""
PLAN - the ideal search size for every cluster the literature mentions   [CODE]
===============================================================================
Our step-1 rule picked the field radius from the Galactic latitude only (2-5 deg),
to keep downloads small. This replaces it with a radius that comes from the
cluster itself and from published tails, and estimates what the new downloads cost.
Nothing is downloaded here.

For every cluster named in a tail paper (catalogs/lit_tail_surveys.csv, StarStream's
high- and low-quality lists, the galstreams tracks, our own literature sweep, and the
Piatti & Carballo-Bello 2020 compilation):

  R_phys   1.25 x 8.9 tidal radii. Tidal tails are densest at the first "epicyclic
           overdensities", 8.9 tidal radii from the cluster along the orbit for a flat
           rotation curve (Kuepper et al. 2008, 2012); 1.25 x that keeps both of them
           inside the circle with room for the background.
  R_lit    how far from the cluster published tails reach (galstreams tracks, or the
           extent a paper states).
  R_ideal  max(2, R_phys, R_lit), capped at 10 deg. 10 deg is StarStream's search cone;
           beyond it a tail curves away from a straight line and its motion drifts, so
           following it needs a strip along the orbit rather than a circle.
  drift    how much the orbit's proper motion changes within R_ideal (orbit integrated in
           the MWPotential2014 Galaxy model). The download's motion window must grow by it.

Visible members: stars of the cluster that Gaia sees inside the tidal radius after our
cuts. Measured for the 63 searched clusters; predicted for the rest from mass, distance
and dust, calibrated on the 63. A cluster with fewer than 50 visible members has too
little data (see README).

Practical option (chosen 2026-10-23): new clusters whose field would hold more than
3 million stars are left out, and the five searched clusters in that class keep
today's field. The result is catalogs/field_plan_v3.csv, which steps 1-3 read: which
clusters are in the study, each field's radius and motion window, and how many sky
tiles to ask for per request (about 30,000 stars, so no request hits the server's limit).

Measured star counts (2026-10-23): the density model below learned from the 63 fields,
which are mostly far from the Galactic plane, and it under-predicted fields towards the
bulge by up to 17x (NGC 6681: 0.11 M planned, ~2 M real). catalogs/field_star_counts_v3.csv
holds a direct count for every field that was not yet downloaded (a COUNT query on four
small sky tiles half-way out, scaled to the whole circle), and the 3-million-star rule uses
it where it exists. The tile level and request size are not changed by it, so the download
cache stays valid; step 2 splits requests that turn out too slow.

Writes results/search_size/plan.csv and catalogs/field_plan_v3.csv, and prints the
download estimate. The 63 searched clusters are read from results/_v1_63 (the snapshot
taken before the v3 re-run), so running this again gives the same plan.
Usage:  python plan_search_size.py
"""
import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import skymath as S

HERE = Path(__file__).parent
OUT = HERE / "results" / "search_size"
OUT.mkdir(parents=True, exist_ok=True)

R_CAP, R_FLOOR, MIN_MEMBERS = 10.0, 2.0, 50
HEAVY = 3e6                   # stars: a new field above this is left out (practical option)
STARS_PER_REQUEST = 30000
V1 = HERE / "results" / "_v1_63"
STARS_PER_S = 2000.0          # measured GAVO sync throughput (census download, Oct 2026)
PCB2020 = ("NGC104 NGC288 NGC362 NGC1261 NGC1851 NGC1904 NGC2298 NGC2419 NGC2808 NGC3201 NGC4147 NGC4590 "
           "NGC5024 NGC5053 NGC5139 NGC5272 NGC5466 NGC5634 NGC5694 NGC5824 NGC5904 NGC6205 NGC6229 NGC6266 "
           "NGC6273 NGC6341 NGC6362 NGC6544 NGC6626 NGC6642 NGC6656 NGC6681 NGC6779 NGC6864 NGC7006 NGC7078 "
           "NGC7089 NGC7492 AM4 Crater Eridanus ESO452-SC11 FSR1758 Liller1 Pal1 Pal3 Pal4 Pal5 Pal12 Pal14 "
           "Pal15 Rup106 Whiting1").split()
SGR = {"Arp2", "Ter7", "Ter8", "NGC6715"}


sep_deg = S.sep_deg


# ------------------------------------------------------------ orbit (MWPotential2014)
def orbit_tracks(m, t_myr=600.0, dt_myr=0.25):
    """Orbits of all clusters at once, forward and backward (skymath.py: the
    MWPotential2014 Galaxy model and astropy's Galactocentric frame, in numpy)."""
    p0, v0 = S.icrs_to_galcen(m.ra.values, m.dec.values, m.R_sun.values, m.pmra.values, m.pmdec.values,
                              m.rv.fillna(0).values)
    res = []
    for sign in (+1, -1):
        P, V = S.integrate(p0, v0, sign * t_myr, dt_myr)                  # (n, 3, k)
        ra, dec, _, pmra, pmdec = S.galcen_to_icrs(P.transpose(1, 2, 0), V.transpose(1, 2, 0))
        res.append(dict(ra=ra, dec=dec, pmra=pmra, pmdec=pmdec))           # (k, n)
    return res


def drift_within(tracks, i, row, R):
    """Largest change of the orbit's proper motion within R degrees of the cluster."""
    d = 0.0
    for t in tracks:
        s = sep_deg(row.ra, row.dec, t["ra"][i], t["dec"][i])
        # stop at the first time the orbit leaves the circle (it may come back much later)
        out = np.nonzero(s > R)[0]
        k = out[0] if len(out) else len(s)
        if k:
            d = max(d, float(np.max(np.hypot(t["pmra"][i][:k] - row.pmra, t["pmdec"][i][:k] - row.pmdec))))
    return d


# ------------------------------------------------------------ literature
def norm(name):
    name = name.replace("_", "").replace(" ", "")
    return {"Djor2": "Djor2", "OmegaCen": "NGC5139"}.get(name, name)


def literature(m):
    lit = pd.read_csv(HERE / "catalogs" / "lit_tail_surveys.csv")
    ss = []
    for q in ("high", "low"):
        t = pd.read_csv(HERE / "catalogs" / f"starstream_gc_{q}_quality.txt", sep=r"\s+", comment="#", header=None)
        ss += [(norm(n), f"StarStream {q} quality") for n in t[0]]
    sweep = json.loads((HERE / "results" / "literature.json").read_text(encoding="utf-8"))["cluster_status"]
    manual = json.loads((HERE / "catalogs" / "lit_calibrators_manual.json").read_text(encoding="utf-8"))["cluster_status"]
    tracks = pd.read_csv(HERE / "catalogs" / "galstreams_gc_tracks.csv")
    names = {}
    for c in lit.cluster: names.setdefault(c, set()).add("surveys")
    for c, s in ss: names.setdefault(c, set()).add(s)
    for e in sweep + manual: names.setdefault(norm(e["cluster"]), set()).add("our sweep")
    for c in tracks.cluster.unique(): names.setdefault(c, set()).add("galstreams")
    for c in PCB2020: names.setdefault(c, set()).add("PCB2020")
    unknown = sorted(c for c in names if c not in m.index)
    return lit, tracks, names, unknown


def track_extent(tracks, m):
    """Per cluster: how far its published tails reach, counting only tracks that start
    near the cluster (within 3 deg or 10 tidal radii); detached tracks are noted."""
    rows = {}
    for (cid, name), t in tracks.groupby(["cluster", "track"]):
        if cid not in m.index:
            continue
        row = m.loc[cid]
        s = sep_deg(row.ra, row.dec, t.ra.values, t.dec.values)
        near = s.min() <= max(3.0, 10 * row.r_t_deg)
        e = rows.setdefault(cid, dict(R_track=0.0, tracks=[], detached=[]))
        if near:
            e["R_track"] = max(e["R_track"], float(s.max()))
            e["tracks"].append(f"{name} ({s.max():.0f} deg)")
        else:
            e["detached"].append(f"{name} ({s.min():.0f}-{s.max():.0f} deg away)")
    return rows


# ------------------------------------------------------------ visible members
def members_model(m, ours):
    """log10(visible members / mass) as a function of how far below the Gaia limit the
    cluster's main sequence reaches; quadratic fit to the searched clusters."""
    ag = 2.74 * m.ebv.fillna(m.ebv.median())
    mlim = 20.0 - 5 * np.log10(m.R_sun * 100.0) - ag
    obs = ours["members"].clip(lower=1)
    fit_ids = [c for c in ours.index if c not in SGR]
    x, y = mlim[fit_ids], np.log10(obs[fit_ids] / m.loc[fit_ids, "mass"])
    coef = np.polyfit(x, y, 2)
    scatter = float(np.std(y - np.polyval(coef, x)))
    pred = m.mass * 10 ** np.polyval(coef, mlim)
    return pred, mlim, coef, scatter


# ------------------------------------------------------------ download cost
def density_model(m, ours):
    """Stars per square degree in a +-2 mas/yr window at G < 20.5, from the 63 fields,
    as a function of Galactic latitude and longitude."""
    d = ours.dropna(subset=["rows"])
    area = np.pi * d.R_now ** 2
    dens = d.rows / area / (d.box_now / 2.0) ** 2
    lrad = np.radians(m.loc[d.index, "l"])
    X = np.column_stack([np.ones(len(d)), np.log10(np.abs(m.loc[d.index, "b"])), np.cos(lrad)])
    coef, *_ = np.linalg.lstsq(X, np.log10(dens), rcond=None)
    scatter = float(np.std(np.log10(dens) - X @ coef))
    lr = np.radians(m.l)
    Xall = np.column_stack([np.ones(len(m)), np.log10(np.abs(m.b).clip(lower=1)), np.cos(lr)])
    return pd.Series(10 ** (Xall @ coef), index=m.index), dens, scatter


def main():
    m = pd.read_csv(HERE / "catalogs" / "master_clusters.csv").set_index("id")
    lit, tracks, named, unknown = literature(m)
    ext = track_extent(tracks, m)

    # our 63 searched clusters
    rows = []
    for f in sorted(glob.glob(str(V1 / "tails" / "*.json"))):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        c = d["cluster"]
        meta = json.loads((HERE / "gaia_fields" / f"{c}_field.json").read_text())
        rows.append(dict(id=c, members=d["n_inside_rt"] - d["bg_inside_rt"], R_now=meta["radius_deg"],
                         box_now=meta["pm_box"], n_field=d["n_field"], shape=d["shape"]))
    ours = pd.DataFrame(rows).set_index("id")
    # field rows (after the download cuts) from the saved files
    ours["rows"] = [len(pd.read_csv(HERE / "gaia_fields" / f"{c}_field.csv.gz", usecols=["source_id"])) for c in ours.index]

    pred, mlim, mcoef, mscat = members_model(m, ours)
    dens, dens_obs, dscat = density_model(m, ours)

    cand = sorted(set(named) & set(m.index) | set(ours.index))
    tr = orbit_tracks(m.loc[cand])
    out = []
    for i, cid in enumerate(cand):
        row = m.loc[cid]
        searched = cid in ours.index
        members = float(ours.loc[cid, "members"]) if searched else float(pred[cid])
        lit_c = lit[lit.cluster == cid]
        e = ext.get(cid, {})
        R_lit = max([0.0, e.get("R_track", 0.0)] + list(lit_c.extent_deg.dropna()))
        R_phys = 1.25 * 8.9 * row.r_t_deg
        R_ideal = float(min(R_CAP, max(R_FLOOR, R_phys, R_lit)))
        drift = drift_within(tr, i, row, R_ideal)
        box = round(max(2.0, 2.0 + drift), 1)
        ebv = row.ebv
        if members < MIN_MEMBERS:
            decision = "remove: too little data" if searched else "skip: too little data"
        elif np.isfinite(ebv) and ebv > 1.0:
            decision = "remove: too much dust" if searched else "skip: too much dust (E(B-V) > 1)"
        elif cid in SGR:
            decision = "keep (inside Sagittarius)" if searched else "add (inside Sagittarius)"
        else:
            decision = "keep" if searched else "add"
        # download: what is not yet on disk, and the whole new field (step 2 fetches it whole)
        if searched:
            R0_, b0 = float(ours.loc[cid, "R_now"]), float(ours.loc[cid, "box_now"])
            d_box = ours.loc[cid, "rows"] / (np.pi * R0_ ** 2) / (b0 / 2) ** 2
            new_rows = d_box * (np.pi * R_ideal ** 2 * (box / 2) ** 2 - np.pi * min(R0_, R_ideal) ** 2 * (min(b0, box) / 2) ** 2)
        else:
            R0_, b0 = 0.0, 0.0
            d_box = dens[cid]
            new_rows = d_box * np.pi * R_ideal ** 2 * (box / 2) ** 2
        per_deg2 = d_box * (box / 2) ** 2                    # stars per square degree in the new window
        field_rows = per_deg2 * np.pi * R_ideal ** 2
        out.append(dict(cluster=cid, searched=searched, decision=decision, members=round(members),
                        members_predicted=not searched, R_sun=row.R_sun, b=round(row.b, 1), ebv=ebv,
                        r_t_deg=round(row.r_t_deg, 3), R_phys=round(R_phys, 2), R_lit=round(R_lit, 1),
                        R_ideal=round(R_ideal, 1), R_now=R0_, pm_drift=round(drift, 2), box_ideal=box, box_now=b0,
                        lit_continues_beyond=R_lit > R_CAP, new_rows=max(0, int(new_rows)),
                        field_rows=int(field_rows), stars_per_deg2=round(float(per_deg2), 1),
                        named_by="; ".join(sorted(named.get(cid, []))),
                        lit_results="; ".join(f"{s}: {r}" for s, r in zip(lit_c.source, lit_c.result)),
                        tracks="; ".join(e.get("tracks", [])), detached="; ".join(e.get("detached", []))))
    p = pd.DataFrame(out)
    p.to_csv(OUT / "plan.csv", index=False)

    keep = p[p.decision.str.startswith(("keep", "add"))]
    bytes_per_row = sum((HERE / "gaia_fields" / f"{c}_field.csv.gz").stat().st_size for c in ours.index) / ours.rows.sum()
    print(f"members model: log10(N/M) = poly2(Gaia depth below turn-off), scatter {mscat:.2f} dex")
    print(f"density model: scatter {dscat:.2f} dex")
    print(f"named clusters not in the 165-cluster catalogue: {unknown}")
    print(p.decision.value_counts().to_string())
    print(f"\nkept/added: {len(keep)}; new stars {keep.new_rows.sum() / 1e6:.1f} M; "
          f"~{keep.new_rows.sum() * bytes_per_row / 1e9:.1f} GB; "
          f"~{keep.new_rows.sum() / STARS_PER_S / 3600:.1f} h at {STARS_PER_S:.0f} stars/s")
    big = keep[keep.new_rows > HEAVY]
    print(f"fields above 3 M stars: {len(big)} with {big.new_rows.sum() / 1e6:.1f} M stars: "
          + ", ".join(f"{c} ({n / 1e6:.0f} M)" for c, n in zip(big.cluster, big.new_rows)))
    write_v3_plan(p, bytes_per_row)
    cols = ["cluster", "decision", "members", "R_sun", "b", "r_t_deg", "R_phys", "R_lit", "R_ideal", "R_now",
            "pm_drift", "box_ideal", "new_rows"]
    pd.set_option("display.width", 250)
    print(p.sort_values(["decision", "cluster"])[cols].to_string(index=False))


def tiles_per_request(per_deg2):
    """HEALPix level and tiles per request so one request holds ~30,000 stars."""
    for level, cap in ((6, 12), (8, 48), (9, 64)):
        area = 41252.96 / (12 * 4 ** level)
        n = int(STARS_PER_REQUEST // max(per_deg2 * area, 1.0))
        if n >= 2 or level == 9:
            return level, int(np.clip(n, 1, cap))


def write_v3_plan(p, bytes_per_row):
    mpath = HERE / "catalogs" / "field_star_counts_v3.csv"
    measured = pd.read_csv(mpath).set_index("id")["measured_stars"] if mpath.exists() else pd.Series(dtype=float)
    rows = []
    for r in p.itertuples():
        # stars still to fetch: the measured count where we have one, minus what a searched
        # cluster's old field already holds (its old circle and motion window)
        new = r.new_rows
        if r.cluster in measured.index and measured[r.cluster] >= 0:
            new = float(measured[r.cluster])
            if r.searched:
                new -= r.field_rows * min(r.R_now, r.R_ideal) ** 2 / r.R_ideal ** 2 * (min(r.box_now, r.box_ideal) / r.box_ideal) ** 2
        heavy = new > HEAVY
        if r.decision.startswith(("remove", "skip")):
            status, source = r.decision, "none"
        elif r.cluster == "NGC6715":
            status, source = "skip: nucleus of the Sagittarius dwarf galaxy", "none"
        elif heavy and not r.searched:
            status, source = "skip: field above 3 million stars (practical option)", "none"
        elif heavy:
            status, source = "study (today's field kept: a full-size field is above 3 million stars)", "v1"
        else:
            status, source = "study", "v3"
        radius, box = (r.R_ideal, r.box_ideal) if source == "v3" else (r.R_now, r.box_now)
        level, tiles = tiles_per_request(r.stars_per_deg2) if source == "v3" else (6, 12)
        rows.append(dict(id=r.cluster, in_study=status.startswith("study"), status=status, source=source,
                         radius_deg=radius, pm_box=box, level=level, tiles_per_query=tiles,
                         expected_stars=int(r.field_rows) if source == "v3" else 0,
                         measured_stars=int(measured[r.cluster]) if r.cluster in measured.index else None,
                         R_ideal=r.R_ideal, pm_drift=r.pm_drift, members=r.members))
    v3 = pd.DataFrame(rows)
    v3.to_csv(HERE / "catalogs" / "field_plan_v3.csv", index=False)
    d = v3[v3.source == "v3"]
    n = d.expected_stars.sum()
    print()
    print(f"PRACTICAL OPTION: {int(v3.in_study.sum())} clusters in the study "
          f"({(v3.source == 'v1').sum()} keep today's field); {len(d)} fields to download whole: "
          f"~{n / 1e6:.1f} M stars, ~{n * bytes_per_row / 1e9:.1f} GB, ~{n / STARS_PER_S / 3600:.1f} h")
    print(v3.status.value_counts().to_string())


if __name__ == "__main__":
    main()
