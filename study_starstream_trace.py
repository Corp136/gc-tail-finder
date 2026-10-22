"""
SIDE STUDY - where do StarStream's tail stars go in our search?   [CODE]
=======================================================================
StarStream (Chen, Gnedin & Price-Whelan 2025) published its tail stars (membership
probability > 0.5) for 34 "high quality" clusters. For every cluster we share, this
follows each of their stars through our own steps, in order, and records the step
that removed it:

  outside field   further from the cluster than our download circle
  pm window       outside the +-pm_box mas/yr motion window of the download
  too faint       G >= 20.5 (download) or G >= 20.0 (step 3 quality cut)
  not downloaded  inside the circle and window but not in our file (should be 0)
  quality         RUWE >= 1.4, no BP-RP colour, or BP/RP flux excess
  neighbour mask  under the mask of a neighbouring cluster / the Magellanic Clouds
  parallax        parallax disagrees with the cluster's distance
  motion          proper-motion chi2 >= 6
  colour          off our colour-magnitude ridge
  kept            survives all cuts, i.e. is one of our candidate stars

The parallax, motion and colour tests are step 3's own: when step 3 follows the orbit
(version 3 fields), they are centred on the orbit's motion and distance at each star.

It then compares the kept stars in our tail zone (1.5 tidal radii to 0.9 x field radius)
with the number of ordinary field stars our background model expects there.

Writes results/starstream_trace/:
  trace_<cluster>.csv   one row per StarStream star with the step that removed it
  summary.csv           per cluster: counts at each step, tail-zone numbers
  NGC7089.png           M2: StarStream's stars on our map, coloured by the step that removed them

Usage:  python study_starstream_trace.py            (all shared clusters, ~3 minutes)
        python study_starstream_trace.py NGC7089    (one cluster)
"""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

import step3_tail_search as T

HERE = Path(__file__).parent
OUT = HERE / "results" / "starstream_trace"
OUT.mkdir(parents=True, exist_ok=True)
STEPS = ["outside field", "pm window", "too faint", "not downloaded", "quality", "neighbour mask",
         "parallax", "motion", "colour", "kept"]


def read_starstream(path):
    """StarStream's HDF5 file, read with the pure-Python reader pyfive (this PC's
    security policy blocks the compiled h5py). pyfive imports numcodecs only for an
    HDF5 checksum filter the file does not use, so a stand-in is enough."""
    if "numcodecs" not in sys.modules:
        stub = types.ModuleType("numcodecs")
        stub.Fletcher32 = lambda *a, **k: None
        sys.modules["numcodecs"] = stub
    import pyfive
    f = pyfive.File(str(path))
    out = {}
    for k in f.keys():
        g = f[k]
        out[k.replace("_", "")] = pd.DataFrame({c: np.asarray(g[c][:]) for c in g.keys()})
    return out


def trace(cid, ss, master):
    row = master.loc[cid].rename(cid)
    P = T.prepare(cid, row, master)
    R, rt, d, sig0, pm0 = P["R"], P["rt"], P["d"], P["sig0"], P["pm0"]
    meta = T.json.loads(T.field_file(cid, "_field.json").read_text())
    box = float(meta["pm_box"])
    raw = pd.read_csv(T.field_file(cid, "_field.csv.gz")).set_index("source_id")

    s = ss.copy()
    s["x"], s["y"] = T.gnomonic(s["ra"].to_numpy(), s["dec"].to_numpy(), row.ra, row.dec)
    s["r"] = np.hypot(s["x"], s["y"])
    s["step"] = ""

    def drop(mask, name):
        m = (s["step"] == "") & mask
        s.loc[m, "step"] = name

    drop(s["r"] >= R, "outside field")
    drop((np.abs(s["pmra"] - pm0[0]) > box) | (np.abs(s["pmdec"] - pm0[1]) > box), "pm window")
    drop(s["G"] >= 20.5, "too faint")
    drop(~s["source_id"].isin(raw.index), "not downloaded")

    # our own columns for the stars we have
    have = s["step"] == ""
    g = raw.loc[s.loc[have, "source_id"]].reset_index()
    g.index = s.index[have]
    drop(pd.Series(g["phot_g_mean_mag"] >= T.G_MAX, index=g.index).reindex(s.index, fill_value=False), "too faint")
    qual_ok = pd.Series(False, index=s.index)
    qual_ok[T.quality(g).index] = True
    drop(have & ~qual_ok, "quality")
    for (_, mx, my, mr) in P["masks"]:
        drop(np.hypot(s["x"] - mx, s["y"] - my) <= mr, "neighbour mask")
    left = s["step"] == ""
    g = g.loc[s.index[left]]
    pm_exp, d_exp, dG = pm0, d, None
    if P["drift"]["corrected"]:
        gx, gy = T.gnomonic(g["ra"].to_numpy(), g["dec"].to_numpy(), row.ra, row.dec)
        pm_exp, d_exp, _, _ = T.orbit_expectation(row, R, gx, gy)
        dG = 5 * np.log10(d_exp / d)
    tests = [("parallax", T.plx_select(g, d_exp)),
             ("motion", T.pm_select(g, pm_exp, d_exp, sig0)),
             ("colour", pd.Series(T.cmd_select(g, P["mids"], P["med"], P["wid"], dG), index=g.index))]
    for name, ok in tests:
        drop(pd.Series(~ok.to_numpy(), index=g.index).reindex(s.index, fill_value=False), name)
    s.loc[s["step"] == "", "step"] = "kept"
    s.to_csv(OUT / f"trace_{cid}.csv", index=False)

    # tail zone: stars our line test looks at
    a, b = 1.5 * rt, 0.9 * R
    H, lam, _ = P["build"](P["cand"], P["s_pix"])
    zone_pix = P["inside"] & (P["RR"] >= a) & (P["RR"] < b)
    cand_r = P["cand"]["r"].to_numpy()
    in_zone = (s["r"] >= a) & (s["r"] < b)
    rec = dict(cluster=cid, n_starstream=len(s), r_t_deg=round(rt, 3), field_radius_deg=R,
               n_inside_field=int((s["r"] < R).sum()), n_inside_rt=int((s["r"] < rt).sum()))
    rec.update({f"n_{k.replace(' ', '_')}": int((s["step"] == k).sum()) for k in STEPS})
    rec.update(zone_starstream=int((in_zone & (s["r"] < R)).sum()),
               zone_starstream_kept=int((in_zone & (s["step"] == "kept")).sum()),
               zone_our_candidates=int(((cand_r >= a) & (cand_r < b)).sum()),
               zone_background_expected=round(float(lam[zone_pix].sum()), 1))
    rec["zone_kept_over_sqrt_bg"] = round(rec["zone_starstream_kept"] / np.sqrt(max(rec["zone_background_expected"], 1)), 2)

    # Strip along the orbit through the cluster (both arms), as wide as our arm strips.
    # Real extra stars there must raise the TOTAL star count above the off-strip density;
    # StarStream's own stars piling up in the strip shows only where its model looks.
    hw = max(rt, 2 * P["pix"])
    th = np.radians(row.pa_orbit_deg)
    across = lambda x, y: np.abs(x * np.cos(th) - y * np.sin(th))
    # The off-strip density is taken ring by ring, so a round halo (more stars close to
    # the cluster in every direction) does not count as extra stars in the strip.
    ps = across(P["X"], P["Y"]) < hw
    rings = np.geomspace(a, b, 9)

    def strip_vs_rest(x, y):
        r, on = np.hypot(x, y), across(x, y) < hw
        n_on, expect = 0, 0.0
        for lo, hi in zip(rings[:-1], rings[1:]):
            pr = P["inside"] & (P["RR"] >= lo) & (P["RR"] < hi)
            sr = (r >= lo) & (r < hi)
            n_on += int((sr & on).sum())
            expect += float((sr & ~on).sum()) * (pr & ps).sum() / max((pr & ~ps).sum(), 1)
        return n_on, expect

    n_strip, bg_strip = strip_vs_rest(P["cand"]["x"].to_numpy(), P["cand"]["y"].to_numpy())
    k = s[(s["step"] == "kept") & in_zone]
    k_on, k_expect = strip_vs_rest(k["x"].to_numpy(), k["y"].to_numpy())
    ctrl = []
    for c in P["controls"]:
        n_c, bg_c = strip_vs_rest(c["x"].to_numpy(), c["y"].to_numpy())
        ctrl.append((n_c - bg_c) / np.sqrt(max(bg_c, 1.0)))
    rec.update(strip_half_width_deg=round(hw, 3), strip_our_stars=n_strip, strip_background=round(bg_strip, 1),
               strip_excess=round(n_strip - bg_strip, 1),
               strip_excess_sig=round((n_strip - bg_strip) / np.sqrt(max(bg_strip, 1.0)), 2),
               strip_controls_max_sig=round(float(np.max(ctrl)), 2),
               strip_starstream=k_on, strip_starstream_pileup=round(k_on - k_expect, 1))
    return rec, s, P


def plot_m2(s, P, cid="NGC7089"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R, rt = P["R"], P["rt"]
    col = {"kept": "#ffd166", "motion": "#ef476f", "colour": "#c77dff", "parallax": "#4cc9f0",
           "quality": "#8d99ae", "pm window": "#f78c6b", "too faint": "#6c757d", "neighbour mask": "#adb5bd",
           "not downloaded": "#ffffff"}
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    c = P["cand"]
    ax.scatter(c["x"], c["y"], s=1, c="#3a4660", lw=0, label=f"our candidate stars (n={len(c)})")
    for k, cc in col.items():
        m = (s["step"] == k) & (s["r"] < R)
        if m.any():
            ax.scatter(s.loc[m, "x"], s.loc[m, "y"], s=10, c=cc, lw=0,
                       label=f"StarStream star, {'kept by us' if k == 'kept' else 'removed by: ' + k} ({m.sum()})")
    ax.add_patch(plt.Circle((0, 0), rt, fill=False, ec="#a6ccff", ls="--", lw=1))
    ax.add_patch(plt.Circle((0, 0), R, fill=False, ec="#5c6b8a", lw=1))
    pa = np.radians(T_row_pa)
    ax.plot([-R * np.sin(pa), R * np.sin(pa)], [-R * np.cos(pa), R * np.cos(pa)], color="#7fd6a6", lw=1, ls=":")
    ax.set_xlim(R, -R); ax.set_ylim(-R, R); ax.set_aspect("equal")
    ax.set_xlabel("east  <-  degrees  ->  west"); ax.set_ylabel("degrees north")
    ax.set_title(f"{cid} (M2): StarStream's tail stars inside our {R:.0f}° field", fontsize=11)
    ax.legend(fontsize=7, loc="lower left", framealpha=0.85)
    ax.set_facecolor("#0d1424")
    fig.savefig(OUT / f"{cid}.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def main():
    master = pd.read_csv(HERE / "catalogs" / "master_clusters.csv").set_index("id")
    ss_all = read_starstream(HERE / "catalogs" / "starstream_starstream_gaia_dr3_high_quality.hdf5")
    ours = set(T.all_field_ids(include_extra=False))
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    shared = sorted(c for c in ss_all if c in ours and (not only or c in only))
    rows = []
    global T_row_pa
    for cid in shared:
        rec, s, P = trace(cid, ss_all[cid], master)
        rows.append(rec)
        print(f"{cid:9s} {rec['n_starstream']:5d} StarStream stars; {rec['n_inside_field']:4d} inside our field; "
              f"{rec['n_kept']:4d} kept; tail zone: {rec['zone_starstream_kept']:3d} kept vs "
              f"{rec['zone_background_expected']:7.1f} background stars expected", flush=True)
        if cid == "NGC7089":
            T_row_pa = float(master.loc[cid, "pa_orbit_deg"])
            plot_m2(s, P)
    d = pd.DataFrame(rows)
    if not only:
        d.to_csv(OUT / "summary.csv", index=False)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
