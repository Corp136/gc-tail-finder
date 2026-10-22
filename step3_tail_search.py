"""
STEP 3 - Look for tidal tails in each downloaded field   [CODE][REPEAT]
=======================================================================
Plain idea (same as the July pilot, done more carefully):
  1. keep only good-quality Gaia stars
  2. keep stars that could belong to the cluster:
       - same distance (parallax agrees with the cluster's)
       - moves like the cluster (proper motion close to the cluster's)
       - same colour-magnitude "fingerprint" (on the cluster's CMD sequence)
  3. make a map of where those stars sit on the sky
  4. subtract a smooth background (field stars that pass the cuts by chance)
  5. ask: is what's left stretched along one line through the cluster?

What is NEW compared with tidal_study/tidal_pipeline.py (July pilot):
  * CONTROL SAMPLES: four fake "clusters" with the same cuts but a proper
    motion shifted by ~1.2 mas/yr. They share every instrument pattern
    (Gaia scan stripes, dust, the Milky Way density gradient) but contain
    no tail - so if a control also shows a "tail", the signal is not real.
  * RIGHT REFERENCE DIRECTION: tails trace the ORBIT, whose direction on the
    sky needs the Sun's own motion removed (pa_orbit_deg from STEP 1). The
    pilot used the raw proper motion, which for NGC 104 points 128 deg away.
  * S-SHAPE TEST: close to the cluster (1.5-4 tidal radii) theory says the
    tails first stick out toward/away from the Galactic Centre, then bend to
    follow the orbit further out. We measure the tail direction in both
    zones separately and compare with pa_gc_deg and pa_orbit_deg.
  * BACKGROUND: a smooth 2-D surface fitted to the whole field (with the
    cluster and any bright excess masked), instead of "the field edge".
  * PM cut scaled by each star's own error + the cluster's internal motion.
  * FOLLOW THE ORBIT (2026-10-23, the v3 fields of up to 10 deg): far from the cluster a
    tail star no longer moves exactly like the cluster, and it sits at a different
    distance. Each star is now compared with the nearest point of the cluster's orbit
    (skymath.orbit_track, MWPotential2014): the motion cut is centred on the orbit's
    proper motion there, the parallax cut on its distance, and the star's magnitude is
    corrected for the distance difference before the colour-magnitude cut. The control
    samples get the same correction. --no-drift switches it off (for comparisons).
    It is only used when the field's download window is wide enough for it (window
    >= 2 + the orbit's drift, which is how the v3 windows were sized): otherwise the
    shifted cut would reach for stars that were never downloaded, and the fake clusters,
    already 1.3 mas/yr off-centre, would lose stars first (the trap found by
    study_orbit_track.py, task Q8). The six clusters that kept their old, narrower
    downloads therefore use the fixed cut, as before.
  * TEST RADIUS (2026-10-23): the straight-line and shape tests look out to at most
    TEST_RMAX = 5 deg, the largest radius the first version used. On the 10-deg fields the
    line statistic peaks at 4-5 deg for every tail checked (Pal 5, NGC 5466, M5, M30,
    NGC 362) and falls further out, where a tail has thinned or bent away from a straight
    line and the extra sky only adds noise (Pal 5: 7.0 sigma out to 4 deg, 2.0 out to
    9 deg). The rest of the field is still used: for the background, for the
    orbit-following cuts, and for a separate "far" zone (5 deg to the edge) whose line
    strength is reported as tail_sig_far.

Numbers reported per cluster (results/tails/<cid>.json):
  tail_sig        how strongly the extra stars line up along one axis,
                  in sigma (> 3 = unlikely to be luck)
  control_sig_max the same number for the 4 fake-PM control samples
                  (a real tail should beat all of them clearly)
  tail_pa_*       the tail's direction (deg E of N, 0-180 since a tail
                  has two ends)
  dpa_orbit_*     angle between tail and orbit direction (0 = aligned)
  dpa_gc_*        angle between tail and the Galactic-Centre direction
  xt_excess       extra stars between 1 and 3 tidal radii beyond background
  xt_frac         xt_excess / stars inside the tidal radius
  verdict         "tail", "extra-tidal excess", "nothing detected",
                  or "unreliable" (controls as strong as the cluster)
"""
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import skymath

HERE = Path(__file__).parent
FIELDS = HERE / "gaia_fields"
# Full census (2026-10-20): fields beyond the first 63 live in a local, unsynced folder
# (see step2 --all). field_file() looks in gaia_fields/ first, then there.
EXTRA_FIELDS = Path(os.environ.get("TIDAL_EXTRA_FIELDS", str(Path.home() / "GaiaData" / "gaia_fields")))


# Ideal search sizes (2026-10-23, plan_search_size.py): catalogs/field_plan_v3.csv lists the
# clusters in the study and where each field lives - "v3" fields (re-downloaded at the ideal
# radius) in a local, unsynced folder, "v1" fields (kept at today's size) in gaia_fields/.
# --v1 ignores the plan and searches the original 63 fields as before.
FIELDS_V3 = Path(os.environ.get("TIDAL_FIELDS_V3", str(Path.home() / "GaiaData" / "fields_v3")))
PLAN_V3 = HERE / "catalogs" / "field_plan_v3.csv"
_V3 = pd.read_csv(PLAN_V3).set_index("id") if PLAN_V3.exists() and "--v1" not in sys.argv else None
DRIFT = "--no-drift" not in sys.argv


def field_file(cid, suffix):
    """The v3 field if the plan says so; else gaia_fields/<cid><suffix> if it exists,
    else the same name in EXTRA_FIELDS."""
    if _V3 is not None and cid in _V3.index and _V3.loc[cid, "source"] == "v3":
        return FIELDS_V3 / f"{cid}{suffix}"
    f = FIELDS / f"{cid}{suffix}"
    return f if f.exists() or not (EXTRA_FIELDS / f"{cid}{suffix}").exists() else EXTRA_FIELDS / f"{cid}{suffix}"


def all_field_ids(include_extra=None):
    """The clusters step 3 searches by default: the clusters in the study (field_plan_v3.csv)
    whose field is on disk. With --v1: the 63 fields in gaia_fields/, plus the full-census
    fields in EXTRA_FIELDS with --with-extra (or include_extra=True)."""
    if _V3 is not None and not include_extra:
        return sorted(c for c in _V3.index[_V3["in_study"]] if field_file(c, "_field.csv.gz").exists())
    if include_extra is None:
        include_extra = "--with-extra" in sys.argv
    dirs = (FIELDS, EXTRA_FIELDS) if include_extra else (FIELDS,)
    ids = {p.name.replace("_field.csv.gz", "") for d in dirs if d.exists() for p in d.glob("*_field.csv.gz")}
    return sorted(ids)
OUT = HERE / "results" / "tails"
K = 4.74047
G_MAX = 20.0             # uniform depth: fainter than this Gaia's scan pattern dominates
NPIX = 90                # map squares across the field (side study study_bin_size.py changes it)
TEST_RMAX = 5.0          # deg: outer limit of the line and shape tests (see the header)
# 8 fake-cluster PM centres on a ring 1.3 mas/yr around the real one
CONTROL_OFFSETS = [(1.3 * np.cos(a), 1.3 * np.sin(a)) for a in np.radians(np.arange(0, 360, 45))]


def clean(o):
    """NaN/inf -> None, numpy scalars -> python, so the JSON is valid."""
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


# ---------------------------------------------------------------- geometry
def gnomonic(ra, dec, ra0, dec0):
    a, d, a0, d0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    xi = np.cos(d) * np.sin(a - a0) / cosc
    eta = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return np.degrees(xi), np.degrees(eta)


def axis_diff(a, b):
    """Angle between two AXES (0-90 deg)."""
    if a is None or b is None or not np.isfinite(a) or not np.isfinite(b):
        return None
    d = abs((a - b) % 180.0)
    return float(min(d, 180.0 - d))


# ------------------------------------------------------------- selection
def quality(df):
    q = (df["ruwe"] < 1.4) & df["bp_rp"].notna() & (df["phot_g_mean_mag"] < G_MAX)
    # BP/RP flux excess: removes blended/contaminated colours (Riello+2021 style, loose)
    c = df["bp_rp"]
    exc = df["phot_bp_rp_excess_factor"]
    c_star = np.where(c < 0.5, 1.154360 + 0.033772 * c + 0.032277 * c ** 2,
                      np.where(c < 4.0, 1.162004 + 0.011464 * c + 0.049255 * c ** 2 - 0.005879 * c ** 3,
                               1.057572 + 0.140537 * c))
    sig_c = 0.0059898 + 8.817481e-12 * df["phot_g_mean_mag"] ** 7.618399
    q &= np.abs(exc - c_star) < 5 * sig_c
    return df[q].copy()


def pm_select(df, pm0, d_kpc, sig0_kms, chi2_max=6.0):
    """Keep stars whose PM is consistent with the cluster's, allowing for
    the star's own error AND the spread of velocities in the cluster/tail."""
    s_int = max(sig0_kms, 3.0) / (K * d_kpc) + 0.03            # mas/yr
    ex = np.hypot(df["pmra_error"], s_int)
    ey = np.hypot(df["pmdec_error"], s_int)
    chi2 = ((df["pmra"] - pm0[0]) / ex) ** 2 + ((df["pmdec"] - pm0[1]) / ey) ** 2
    return chi2 < chi2_max


def plx_select(df, d_kpc):
    plx0 = 1.0 / d_kpc
    return np.abs(df["parallax"] - plx0) < 3.0 * df["parallax_error"] + 0.05


def cmd_locus(sel_inner):
    """Ridge line (median colour per 0.4-mag bin) + width from the cluster's
    own inner stars, which by then are almost all members."""
    g, c = sel_inner["phot_g_mean_mag"].to_numpy(), sel_inner["bp_rp"].to_numpy()
    edges = np.arange(np.floor(g.min() * 2) / 2 if len(g) else 12, G_MAX + 0.4, 0.4)
    mids, med, wid = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (g >= lo) & (g < hi)
        if m.sum() < 8:
            continue
        cc = c[m]
        mu = np.median(cc)
        mad = 1.4826 * np.median(np.abs(cc - mu))
        mids.append(0.5 * (lo + hi)); med.append(mu); wid.append(max(2.0 * mad, 0.06))
    return np.array(mids), np.array(med), np.array(wid)


def cmd_select(df, mids, med, wid, dG=None):
    """dG: how much fainter (positive) each star looks than it would at the cluster's own
    distance; it is subtracted first (orbit-following, see the header)."""
    if len(mids) < 3:
        return np.ones(len(df), bool)
    g = df["phot_g_mean_mag"].to_numpy() - (0.0 if dG is None else dG)
    inside = (g >= mids.min() - 0.3) & (g <= mids.max() + 0.3)
    col = np.interp(g, mids, med); w = np.interp(g, mids, wid)
    return inside & (np.abs(df["bp_rp"].to_numpy() - col) < w)


# ----------------------------------------------------------- background
def fit_background(counts, X, Y, fitmask):
    """Poisson fit of a smooth surface  lambda = exp(quadratic in x, y)."""
    x, y, n = X[fitmask], Y[fitmask], counts[fitmask]
    if n.sum() < 40:                       # too few stars for a shaped surface
        return np.full_like(X, max(n.mean(), 1e-6) if len(n) else 1e-6)
    sc = max(np.abs(X).max(), 1e-9)        # work in units of the field radius
    x, y = x / sc, y / sc
    A = np.vstack([np.ones_like(x), x, y, x * x, x * y, y * y]).T

    def nll(p):
        lam = np.exp(np.clip(A @ p, -30, 30))
        return np.sum(lam - n * np.log(lam + 1e-300))
    p0 = np.zeros(6); p0[0] = np.log(max(n.mean(), 1e-3))
    res = optimize.minimize(nll, p0, method="L-BFGS-B")
    if not np.all(np.isfinite(res.x)):
        res.x = p0
    Xs, Ys = X / sc, Y / sc
    Afull = np.stack([np.ones_like(Xs), Xs, Ys, Xs * Xs, Xs * Ys, Ys * Ys], axis=-1)
    lam = np.exp(np.clip(Afull @ res.x, -30, 30))
    # a smooth background can't exceed ~5x the busiest fitted pixel
    return np.minimum(lam, 5.0 * max(n.max(), 1.0))


def significance_map(counts, lam, s_pix):
    sm_n = gaussian_filter(counts, s_pix, mode="constant")
    sm_l = gaussian_filter(lam, s_pix, mode="constant")
    var = gaussian_filter(lam, s_pix / np.sqrt(2), mode="constant") / (4 * np.pi * s_pix ** 2)
    return (sm_n - sm_l) / np.sqrt(np.maximum(var, 1e-12)), sm_n, sm_l


def m2_mode(xs, ys, X, Y, lam, pixmask, rin, rout):
    """Bisymmetric (m=2) excess of stars in an annulus: a pair of opposite
    tails is exactly an m=2 pattern. Returns significance, PA (0-180), excess."""
    r = np.hypot(xs, ys); sel = (r >= rin) & (r < rout)
    th = np.arctan2(xs[sel], ys[sel])                      # PA in radians
    R = np.hypot(X, Y); pm = pixmask & (R >= rin) & (R < rout)
    thp = np.arctan2(X[pm], Y[pm])
    z_obs = np.sum(np.exp(2j * th))
    z_bg = np.sum(lam[pm] * np.exp(2j * thp))
    n_obs, n_bg = int(sel.sum()), float(lam[pm].sum())
    z = z_obs - z_bg
    if n_obs < 5:
        return None, None, n_obs - n_bg, n_obs
    # noise of each component of z is ~ sqrt(N/2); use the larger of the
    # observed and expected counts so a bad background can't fake a signal
    sig = float(abs(z) / np.sqrt(max(n_obs, n_bg) / 2.0))
    pa = float(np.degrees(0.5 * np.angle(z)) % 180.0)
    return sig, pa, n_obs - n_bg, n_obs


def m1_mode(xs, ys, X, Y, lam, pixmask, rin, rout):
    """Lopsided (m=1) excess in an annulus: extra stars on ONE side only.
    Returns significance and the PA (0-360) of the heavier side."""
    r = np.hypot(xs, ys); sel = (r >= rin) & (r < rout)
    th = np.arctan2(xs[sel], ys[sel])
    R = np.hypot(X, Y); pm = pixmask & (R >= rin) & (R < rout)
    thp = np.arctan2(X[pm], Y[pm])
    z = np.sum(np.exp(1j * th)) - np.sum(lam[pm] * np.exp(1j * thp))
    n_obs, n_bg = int(sel.sum()), float(lam[pm].sum())
    if n_obs < 5:
        return None, None
    return float(abs(z) / np.sqrt(max(n_obs, n_bg) / 2.0)), float(np.degrees(np.angle(z)) % 360.0)


def arm_sig(xs, ys, X, Y, lam, pixmask, rin, rout, pa, half_width):
    """Excess of stars in a straight strip leaving the cluster along position angle pa
    (from rin to rout, +-half_width across), in units of the background's Poisson noise.
    A tail is about as wide as the cluster's tidal radius, so half_width ~ r_t."""
    if pa is None:
        return None
    ux, uy = np.sin(np.radians(pa)), np.cos(np.radians(pa))
    def ins(xx, yy):
        s = xx * ux + yy * uy
        return (np.abs(-xx * uy + yy * ux) < half_width) & (s >= rin) & (s < rout)
    n = int(ins(xs, ys).sum())
    bg = float(lam[pixmask & ins(X, Y)].sum())
    return float((n - bg) / np.sqrt(max(bg, 1.0)))


def shape_metrics(xs, ys, X, Y, lam, pixmask, rt, R):
    """Everything the shape label needs, for one sample (the cluster or one control)."""
    a, b = 1.5 * rt, 0.9 * R
    hw = max(rt, 2.0 * (X[1, 0] - X[0, 0]))          # strip half-width: r_t, at least 2 map pixels
    m2s, m2pa, _, _ = m2_mode(xs, ys, X, Y, lam, pixmask, a, b)
    m1s, m1pa = m1_mode(xs, ys, X, Y, lam, pixmask, a, b)
    out = dict(m2_sig=m2s, m2_pa=m2pa, m1_sig=m1s, m1_pa=m1pa)
    out["arm_a"] = arm_sig(xs, ys, X, Y, lam, pixmask, a, b, m2pa, hw)
    out["arm_b"] = arm_sig(xs, ys, X, Y, lam, pixmask, a, b, None if m2pa is None else m2pa + 180.0, hw)
    out["arm_m1"] = arm_sig(xs, ys, X, Y, lam, pixmask, a, b, m1pa, hw)
    n = int((np.hypot(xs, ys) >= a).sum() - (np.hypot(xs, ys) >= b).sum())
    rr = np.hypot(X, Y); bg = float(lam[pixmask & (rr >= a) & (rr < b)].sum())
    out["ring_sig"] = float((n - bg) / np.sqrt(max(bg, 1.0)))
    return {k: (None if v is None else round(float(v), 2)) for k, v in out.items()}



# Clusters that sit inside the Sagittarius dwarf galaxy: its own stars share
# their motion and distance, so any "tail" is really Sagittarius.
SGR_MEMBERS = {"Arp2", "Ter7", "Ter8", "NGC6715"}


SHAPES = ["S-shaped tail", "two-sided tail", "one-sided tail", "round halo", "patchy", "nothing visible"]


def shape_label(m, xt_sig, inner, outer):
    """The shape rule. m = shape_metrics() of one sample; xt_sig = extra stars at
    1-3 r_t (sigma); inner/outer = (sig, pa) of the m=2 axis in the inner (1.5-4 r_t)
    and outer (4 r_t - 0.9 R) zones. Thresholds are the project's usual 3 sigma
    (2 sigma for each arm / zone of a pattern that is already 3 sigma overall)."""
    def ge(v, x):
        return v is not None and v >= x
    if ge(m.get("m2_sig"), 3) and ge(m.get("arm_a"), 2) and ge(m.get("arm_b"), 2):
        (si, pi), (so, po) = inner, outer
        if ge(si, 2) and ge(so, 2) and pi is not None and po is not None and axis_diff(pi, po) >= 30:
            return "S-shaped tail", (f"two arms ({m['m2_sig']:.1f} sigma; arms {m['arm_a']:.1f} and {m['arm_b']:.1f} sigma), "
                                     f"inner and outer parts {axis_diff(pi, po):.0f} deg apart")
        return "two-sided tail", f"two opposite arms ({m['m2_sig']:.1f} sigma; arms {m['arm_a']:.1f} and {m['arm_b']:.1f} sigma)"
    if ge(m.get("m1_sig"), 3) and ge(m.get("arm_m1"), 3):
        return "one-sided tail", f"extra stars on one side ({m['m1_sig']:.1f} sigma, PA {m['m1_pa']:.0f} deg)"
    if ge(xt_sig, 3):
        return "round halo", f"{xt_sig:.1f} sigma extra stars at 1-3 r_t with no direction"
    if ge(m.get("m2_sig"), 3) or ge(m.get("m1_sig"), 3) or ge(m.get("ring_sig"), 3):
        return "patchy", "significant extra stars without a tail or halo pattern"
    return "nothing visible", "no significant extra stars"


def decide_shape(o):
    """Shape label of the cluster, plus warnings. The 8 fake-proper-motion control
    samples do NOT change the label; they only add a warning when they show the
    same shape (dust lanes and Gaia's scan stripes affect them equally)."""
    sm = o.get("shape_metrics") or {}
    z = o.get("zones") or {}
    zi, zo = z.get("inner", {}), z.get("outer", {})
    lab, why = shape_label(sm.get("real", {}), o.get("xt_sig"), (zi.get("sig"), zi.get("pa")), (zo.get("sig"), zo.get("pa")))
    warn = []
    if o["cluster"] in SGR_MEMBERS:
        warn.append("inside the Sagittarius dwarf galaxy, whose stars share the cluster's motion and distance")
    if o.get("small_field"):
        warn.append("the field reaches less than 3 tidal radii")
    if lab != "nothing visible":
        ctrl = sm.get("controls") or []
        xs = o.get("xt_control_sig") or [None] * len(ctrl)
        same = 0
        for k, cm in enumerate(ctrl):
            ci = (zi.get("control_sig", [None] * 8)[k], zi.get("control_pa", [None] * 8)[k])
            co = (zo.get("control_sig", [None] * 8)[k], zo.get("control_pa", [None] * 8)[k])
            cl, _ = shape_label(cm, xs[k] if k < len(xs) else None, ci, co)
            same += cl == lab or (lab in ("two-sided tail", "S-shaped tail") and cl in ("two-sided tail", "S-shaped tail"))
        if same:
            warn.append(f"{same} of {len(ctrl)} fake clusters (same sky, shifted motion) show the same shape, "
                        "so dust or Gaia's scan stripes may produce it")
    return lab, why, "; ".join(warn) if warn else None


def decide_verdict(o):
    """One place for the rules (see README):
      tail                : two-sided alignment >= 3 sigma, >= 3 sigma above the
                            control average, beats every control, and - where the
                            controls themselves show >= 3 sigma structure (dusty or
                            crowded fields) - at least TWICE the strongest control
      extra-tidal excess  : >= 3 sigma more stars between 1 and 3 tidal radii,
                            also >= 3 sigma above the controls
      unreliable          : controls show >= 3 sigma structure and the cluster
                            doesn't clearly beat them, or cluster inside Sagittarius
    """
    cid = o["cluster"]
    if cid in SGR_MEMBERS:
        return "unreliable (inside the Sagittarius dwarf galaxy)", "field dominated by Sagittarius stars with the same motion and distance"
    sig, emp, cmax = o.get("tail_sig"), o.get("tail_sig_vs_controls"), o.get("control_sig_max") or 0.0
    xt, xte = o.get("xt_sig") or 0.0, o.get("xt_sig_vs_controls") or 0.0
    xmax = max(o.get("xt_control_sig") or [0.0])
    noisy = cmax >= 3.0
    if sig is not None and sig >= 3.0 and (emp or 0) >= 3.0 and sig > cmax and (not noisy or sig >= 2.0 * cmax):
        why = f"alignment {sig:.1f} sigma, {emp:.1f} sigma above controls (max control {cmax:.1f})"
        # caution: does the tail point at a masked neighbour (its halo may leak past the mask)?
        pa = o.get("tail_pa_all")
        for nb in o.get("masked_neighbours") or []:
            nb_pa = float(np.degrees(np.arctan2(nb["x"], nb["y"])) % 180.0)
            if pa is not None and axis_diff(pa, nb_pa) is not None and axis_diff(pa, nb_pa) < 15:
                why += f"; CAUTION: axis within {axis_diff(pa, nb_pa):.0f} deg of the direction to {nb['id']} (check by eye)"
        return "tail", why
    if noisy and sig is not None and sig >= 3.0:
        return "unreliable (controls also show structure)", f"cluster {sig:.1f} sigma but a control reaches {cmax:.1f} sigma"
    if xt >= 3.0 and xte >= 3.0 and xt > xmax:
        return "extra-tidal excess", f"{o.get('xt_excess')} extra stars at 1-3 r_t ({xt:.1f} sigma); no clear two-sided tail"
    return "nothing detected", f"alignment {sig if sig is None else round(sig, 1)} sigma, extra-tidal {xt:.1f} sigma"


def reverdict():
    """Re-apply decide_verdict() to saved results (no recomputation)."""
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        d["verdict"], d["verdict_reason"] = decide_verdict(d)
        if d.get("shape_metrics"):
            d["shape"], d["shape_reason"], d["shape_warning"] = decide_shape(d)
        f.write_text(json.dumps(clean(d), allow_nan=False), encoding="utf-8")
    write_summary()


def write_summary():
    rows = []
    for f in sorted(OUT.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows.append({k: v for k, v in d.items() if not isinstance(v, (dict, list))})
    (HERE / "results" / "tail_summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    pd.DataFrame(rows).to_csv(HERE / "results" / "tail_summary.csv", index=False)
    return rows

# ---------------------------------------------------------------- analysis
# Big foreground/background galaxies that sit inside some fields. The SMC is
# 2.3 deg from 47 Tuc (NGC 104) and ~2 deg from NGC 362: its faint stars have
# PM errors big enough to leak through a PM cut, so the region is masked.
DWARFS = [("SMC", 13.187, -72.829, 2.5), ("LMC", 80.894, -69.756, 8.0),
          ("Sgr core", 283.764, -30.480, 2.0)]


def neighbour_masks(cid, row, R, master_all):
    """Other known GCs inside this field (e.g. M53 sits 1 deg from NGC 5053
    with the same motion and distance - it would look like a giant 'tail').
    Returns [(name, x, y, mask_radius_deg)]."""
    out = []
    for oid, o in master_all.iterrows():
        if oid == cid or not np.isfinite(o["ra"]):
            continue
        sep = np.degrees(np.arccos(np.clip(
            np.sin(np.radians(row.dec)) * np.sin(np.radians(o["dec"])) +
            np.cos(np.radians(row.dec)) * np.cos(np.radians(o["dec"])) *
            np.cos(np.radians(o["ra"] - row.ra)), -1, 1)))
        if sep > R + 1.0:
            continue
        x, y = gnomonic(np.array([o["ra"]]), np.array([o["dec"]]), row.ra, row.dec)
        rm = float(np.clip(o["r_t_deg"] if np.isfinite(o["r_t_deg"]) else 0.2, 0.15, 2.0))
        # ...but never over the target cluster itself
        rm = float(min(rm, max(0.15, sep - 1.0 * float(row.r_t_deg))))
        out.append((oid, float(x[0]), float(y[0]), rm))
    for name, ra, dec, rm in DWARFS:
        sep = np.degrees(np.arccos(np.clip(
            np.sin(np.radians(row.dec)) * np.sin(np.radians(dec)) +
            np.cos(np.radians(row.dec)) * np.cos(np.radians(dec)) * np.cos(np.radians(ra - row.ra)), -1, 1)))
        if sep < R + rm:
            x, y = gnomonic(np.array([ra]), np.array([dec]), row.ra, row.dec)
            # never let a galaxy mask reach within 1 tidal radius of the
            # cluster itself (the SMC centre is only ~2 deg from 47 Tuc and
            # NGC 362 - a full 2.5 deg mask would hide the cluster)
            rm_eff = float(min(rm, max(0.3, sep - 1.0 * float(row.r_t_deg))))
            out.append((name, float(x[0]), float(y[0]), rm_eff))
    return out


def orbit_expectation(row, R, x, y):
    """For stars at (x, y): the proper motion and distance of the nearest point of the
    cluster's orbit inside the field (ahead or behind), and the largest drift there."""
    from scipy.spatial import cKDTree
    tr = skymath.orbit_track(row.ra, row.dec, row.R_sun, row.pmra, row.pmdec, row.rv, radius=R + 1.0)
    tx, ty = skymath.gnomonic(tr["ra"], tr["dec"], row.ra, row.dec)
    k = cKDTree(np.column_stack([tx, ty])).query(np.column_stack([x, y]))[1]
    dra, ddec = tr["pmra"][k] - tr["pmra"][0], tr["pmdec"][k] - tr["pmdec"][0]
    # the drift is measured up to where the orbit first leaves the field on each side, as
    # plan_search_size.py did when it sized the download window
    r = np.hypot(tx, ty)
    inside = np.zeros(len(r), bool)
    for side in (1, -1):
        idx = np.nonzero(tr["side"] == side)[0]
        out = np.nonzero(r[idx] > R)[0]
        inside[idx[:out[0]] if len(out) else idx] = True
    inside[0] = True
    drift = float(np.max(np.hypot(tr["pmra"][inside] - tr["pmra"][0], tr["pmdec"][inside] - tr["pmdec"][0])))
    dd = float(np.max(np.abs(tr["d"][inside] / tr["d"][0] - 1)))
    return (row.pmra + dra, row.pmdec + ddec), tr["d"][k] * row.R_sun / tr["d"][0], drift, dd


def prepare(cid, row, master_all=None):
    """Everything up to (and including) the choice of smoothing: the star
    cuts, the real + control samples, the map grid. Shared by analyze() and
    by the fake-tail injection test (step3b) so both use identical cuts."""
    meta = json.loads(field_file(cid, "_field.json").read_text()) if field_file(cid, "_field.json").exists() else None
    df = pd.read_csv(field_file(cid, "_field.csv.gz"))
    R = float(meta["radius_deg"]) if meta else float(df["r_deg"].max())
    df = quality(df)
    df["x"], df["y"] = gnomonic(df["ra"].to_numpy(), df["dec"].to_numpy(), row.ra, row.dec)
    df["r"] = np.hypot(df["x"], df["y"])
    masks = neighbour_masks(cid, row, R, master_all) if master_all is not None else []
    for (_, mx, my, mr) in masks:
        df = df[np.hypot(df["x"] - mx, df["y"] - my) > mr]
    rt = float(row.r_t_deg); d = float(row.R_sun)
    sig0 = float(row.sig0) if np.isfinite(row.sig0) else 5.0
    pm0 = (float(row.pmra), float(row.pmdec))
    use_drift, why = DRIFT, None if DRIFT else "switched off (--no-drift)"
    if DRIFT:
        pm_exp, d_exp, drift, ddist = orbit_expectation(row, R, df["x"].to_numpy(), df["y"].to_numpy())
        box = float(meta["pm_box"]) if meta else 2.0
        if box < 2.0 + drift - 0.1:              # the plan rounded windows to 0.1 mas/yr
            use_drift, why = False, (f"download window +-{box:g} mas/yr is narrower than 2 + the orbit's "
                                     f"drift of {drift:.2f} mas/yr: fixed cut used")
    if use_drift:
        dG = 5 * np.log10(d_exp / d)
    else:
        pm_exp, d_exp, dG = pm0, d, None
        drift, ddist = (drift, ddist) if DRIFT else (0.0, 0.0)
    base = plx_select(df, d_exp)
    in_pm = pm_select(df, pm_exp, d_exp, sig0)
    inner = df[base & in_pm & (df["r"] < 0.5 * rt) & (df["r"] > 0.3 * row.r_hl_deg)]
    if len(inner) < 60:
        inner = df[base & in_pm & (df["r"] < rt)]
    mids, med, wid = cmd_locus(inner)
    in_cmd = cmd_select(df, mids, med, wid, dG)
    cand = df[base & in_pm & in_cmd]
    near_cluster_pm = pm_select(df, pm_exp, d_exp, sig0, chi2_max=11.8)
    controls = [df[base & pm_select(df, (pm_exp[0] + dx, pm_exp[1] + dy), d_exp, sig0) & in_cmd & ~near_cluster_pm]
                for dx, dy in CONTROL_OFFSETS]
    npix = NPIX
    edges = np.linspace(-R, R, npix + 1)
    pix = edges[1] - edges[0]
    cen = 0.5 * (edges[:-1] + edges[1:])
    X, Y = np.meshgrid(cen, cen, indexing="ij")
    RR = np.hypot(X, Y)
    inside = RR < R - 0.7 * pix
    for (_, mx, my, mr) in masks:
        inside &= np.hypot(X - mx, Y - my) > mr + 0.7 * pix
    # sky tiles the download had to skip (47 Tuc / SMC): mask them like a neighbour
    mt = field_file(cid, "_missing_tiles.json")
    if mt.exists():
        info = json.loads(mt.read_text(encoding="utf-8"))
        bad = set(info["tiles"])
        # pixel centres back to RA/Dec (inverse gnomonic), then their tile number
        xr, yr = np.radians(X), np.radians(Y)
        rho = np.hypot(xr, yr); c = np.arctan(rho)
        d0, a0 = np.radians(row.dec), np.radians(row.ra)
        with np.errstate(invalid="ignore", divide="ignore"):
            dec_p = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, yr * np.sin(c) * np.cos(d0) / rho, 0))
            ra_p = a0 + np.arctan2(xr * np.sin(c), rho * np.cos(d0) * np.cos(c) - yr * np.sin(d0) * np.sin(c))
        tiles = skymath.ang2pix_nest(info["level"], np.degrees(ra_p).ravel(), np.degrees(dec_p).ravel()).reshape(X.shape)
        inside &= ~np.isin(tiles, list(bad))
        # and drop any stars there (none were downloaded, but keep it exact)
        st = skymath.ang2pix_nest(info["level"], df["ra"].to_numpy(), df["dec"].to_numpy())
        keep = ~np.isin(st, list(bad))
        df = df[keep]
        cand = cand[np.isin(cand.index, df.index)]
        controls = [c_[np.isin(c_.index, df.index)] for c_ in controls]
    fitmask = inside & (RR > min(3 * rt, 0.6 * R))

    def build(sample_df, s_pix):
        H, _, _ = np.histogram2d(sample_df["x"], sample_df["y"], bins=[edges, edges])
        lam = fit_background(H, X, Y, fitmask)
        S, _, _ = significance_map(H * inside, lam * inside, s_pix)
        return H, lam, S

    s_pix = float(np.clip(0.5 * rt, 0.08, 0.4) / pix)
    H, lam, S = build(cand, s_pix)
    lam_med = float(np.median(lam[fitmask])) if fitmask.any() else 1.0
    s_need = np.sqrt(10.0 / (4 * np.pi * max(lam_med, 1e-6)))
    if s_need > s_pix:
        s_pix = float(min(s_need, npix / 8))
    Rt = min(R, TEST_RMAX)
    zones = {"inner": (1.5 * rt, min(4 * rt, 0.9 * Rt)), "outer": (min(4 * rt, 0.9 * Rt), 0.9 * Rt),
             "all": (1.5 * rt, 0.9 * Rt)}
    if R > Rt + 0.5:
        zones["far"] = (0.9 * Rt, 0.9 * R)
    return dict(df=df, R=R, rt=rt, d=d, sig0=sig0, pm0=pm0, masks=masks, mids=mids, med=med, wid=wid,
                drift=dict(corrected=use_drift, max_pm_drift=round(drift, 3), max_distance_change=round(ddist, 3),
                           note=why),
                cand=cand, controls=controls, npix=npix, edges=edges, pix=pix, X=X, Y=Y, RR=RR,
                inside=inside, s_pix=s_pix, build=build, zones=zones, Rt=Rt)


def analyze(cid, master_row, make_plots=True, master_all=None):
    row = master_row
    P = prepare(cid, row, master_all)
    df, R, rt, d, sig0, pm0, masks = P["df"], P["R"], P["rt"], P["d"], P["sig0"], P["pm0"], P["masks"]
    mids, med, wid, cand, controls = P["mids"], P["med"], P["wid"], P["cand"], P["controls"]
    npix, edges, pix, X, Y, RR, inside, s_pix = (P["npix"], P["edges"], P["pix"], P["X"], P["Y"],
                                                 P["RR"], P["inside"], P["s_pix"])
    H, lam, S = P["build"](cand, s_pix)
    ctrl_maps = [P["build"](c, s_pix) for c in controls]
    # Map for DISPLAY and for picking "extra stars" to plot: leave the cluster
    # itself (r < r_t) out BEFORE smoothing, otherwise its bright core is
    # smeared outward and nearby clusters look like one saturated blob.
    # (The tail test below uses star positions, not this map.)
    disp = inside & (RR > rt)
    S_disp, _, _ = significance_map(H * disp, lam * disp, s_pix)
    zones = P["zones"]
    res_z = {}
    for zname, (a, b) in zones.items():
        if b - a < 2 * pix:
            res_z[zname] = dict(sig=None, pa=None, excess=None, n=0)
            continue
        sig, pa, exc, n = m2_mode(cand["x"].to_numpy(), cand["y"].to_numpy(), X, Y, lam, inside, a, b)
        csig, cpa = [], []
        for c, (Hc, lc, Sc) in zip(controls, ctrl_maps):
            s_c, pa_c, _, _ = m2_mode(c["x"].to_numpy(), c["y"].to_numpy(), X, Y, lc, inside, a, b)
            csig.append(s_c if s_c is not None else 0.0)
            cpa.append(pa_c)
        res_z[zname] = dict(sig=None if sig is None else round(sig, 2),
                            pa=None if pa is None else round(pa, 1),
                            excess=round(float(exc), 1), n=int(n),
                            control_sig=[round(v, 2) for v in csig],
                            control_pa=[None if v is None else round(v, 1) for v in cpa])

    # ---- extra-tidal excess -------------------------------------------------
    def count_in(sample_df, lamgrid, a, b):
        n = int(((sample_df["r"] >= a) & (sample_df["r"] < b)).sum())
        m = inside & (RR >= a) & (RR < b)
        return n, float(lamgrid[m].sum())
    n_xt, bg_xt = count_in(cand, lam, rt, min(3 * rt, 0.9 * R))
    n_in, bg_in = count_in(cand, lam, 0.0, rt)
    xt_excess = n_xt - bg_xt
    xt_sig = xt_excess / np.sqrt(max(bg_xt, 1.0))
    ctrl_xt = []
    for c, (Hc, lc, Sc) in zip(controls, ctrl_maps):
        nc, bc = count_in(c, lc, rt, min(3 * rt, 0.9 * R))
        ctrl_xt.append(round((nc - bc) / np.sqrt(max(bc, 1.0)), 2))

    # ---- radial profile -----------------------------------------------------
    rb = np.geomspace(max(0.3 * rt, 2 * pix), 0.9 * R, 16)
    prof = []
    for a, b in zip(rb[:-1], rb[1:]):
        n, bg = count_in(cand, lam, a, b)
        area = np.pi * (b * b - a * a)
        prof.append(dict(r_in=round(a, 4), r_out=round(b, 4), r_over_rt=round(0.5 * (a + b) / rt, 3),
                         n=n, bg=round(bg, 2), dens_excess=round((n - bg) / area, 3),
                         dens_err=round(np.sqrt(max(n, 1)) / area, 3)))

    # ---- CMD of the excess: stars in significant pixels outside 2 r_t -------
    xi = np.clip(np.searchsorted(edges, cand["x"], side="right") - 1, 0, npix - 1)
    yi = np.clip(np.searchsorted(edges, cand["y"], side="right") - 1, 0, npix - 1)
    tailpix = (S_disp > 3.0) & inside & (RR > 2 * rt)
    in_tail = tailpix[xi, yi] & (cand["r"].to_numpy() > 2 * rt)
    tail_stars = cand[in_tail]

    # ---- shape measurements (cluster and each control) --------------------
    Rt = P["Rt"]
    shape_real = shape_metrics(cand["x"].to_numpy(), cand["y"].to_numpy(), X, Y, lam, inside, rt, Rt)
    shape_ctrl = [shape_metrics(c["x"].to_numpy(), c["y"].to_numpy(), X, Y, lc, inside, rt, Rt)
                  for c, (Hc, lc, Sc) in zip(controls, ctrl_maps)]

    # ---- verdict ------------------------------------------------------------
    main = res_z["all"]
    cs = np.array(main.get("control_sig") or [0.0])
    ctrl_max = float(cs.max())
    # empirical significance: how far above the fake-cluster controls?
    emp = None if main["sig"] is None else float((main["sig"] - cs.mean()) / max(cs.std(ddof=1) if len(cs) > 1 else 1.0, 0.5))
    xs = np.array(ctrl_xt or [0.0])
    xt_emp = float((xt_sig - xs.mean()) / max(xs.std(ddof=1) if len(xs) > 1 else 1.0, 0.5))

    out = dict(
        cluster=cid, R_sun=d, b=float(row.b), r_t_deg=round(rt, 4), field_radius_deg=R,
        field_in_rt=round(R / rt, 2),
        masked_neighbours=[dict(id=m[0], x=round(m[1], 3), y=round(m[2], 3), r=round(m[3], 3)) for m in masks],
        small_field=bool(0.9 * R < 3 * rt),      # field reaches < 3 r_t: tail search limited
        field_version="v1" if _V3 is None or cid not in _V3.index else str(_V3.loc[cid, "source"]),
        test_radius_deg=round(Rt, 2),
        tail_sig_far=(res_z.get("far") or {}).get("sig"), tail_pa_far=(res_z.get("far") or {}).get("pa"),
        orbit_following=P["drift"],
        smoothing_deg=round(s_pix * pix, 3), n_field=int(len(df)), n_candidates=int(len(cand)),
        n_inside_rt=n_in, bg_inside_rt=round(bg_in, 1),
        xt_excess=round(xt_excess, 1), xt_sig=round(float(xt_sig), 2), xt_control_sig=ctrl_xt,
        xt_frac=round(xt_excess / max(n_in - bg_in, 1.0), 4),
        tail_sig=main["sig"], control_sig_max=round(ctrl_max, 2),
        control_sig_mean=round(float(cs.mean()), 2),
        tail_sig_vs_controls=None if emp is None else round(emp, 2),
        xt_sig_vs_controls=round(xt_emp, 2),
        tail_pa_all=main["pa"], tail_pa_inner=res_z["inner"]["pa"], tail_pa_outer=res_z["outer"]["pa"],
        tail_sig_inner=res_z["inner"]["sig"], tail_sig_outer=res_z["outer"]["sig"],
        pa_orbit=round(float(row.pa_orbit_deg) % 180, 1), pa_pm_helio=round(float(row.pa_pm_helio_deg) % 180, 1),
        pa_gc=round(float(row.pa_gc_deg) % 180, 1),
        dpa_orbit_all=axis_diff(main["pa"], row.pa_orbit_deg),
        dpa_orbit_outer=axis_diff(res_z["outer"]["pa"], row.pa_orbit_deg),
        dpa_gc_inner=axis_diff(res_z["inner"]["pa"], row.pa_gc_deg),
        dpa_orbit_inner=axis_diff(res_z["inner"]["pa"], row.pa_orbit_deg),
        dpa_helio_all=axis_diff(main["pa"], row.pa_pm_helio_deg),
        zones=res_z, n_tail_stars=int(len(tail_stars)), verdict=None,
        shape_metrics=dict(real=shape_real, controls=shape_ctrl),
        cmd_ridge=dict(G=mids.round(3).tolist(), color=med.round(4).tolist(), width=wid.round(4).tolist()),
        radial_profile=prof,
    )

    out["verdict"], out["verdict_reason"] = decide_verdict(out)
    out["shape"], out["shape_reason"], out["shape_warning"] = decide_shape(out)
    OUT.mkdir(parents=True, exist_ok=True)
    # compact data for the web app
    step = max(1, npix // 60)
    app = dict(out)
    # hide a band ~2 smoothing lengths wide at the field edge (smoothing artifact)
    show = inside & (RR < R - 2.0 * s_pix * pix) & (RR > rt)
    app["map"] = dict(extent=R, n=int(S_disp[::step, ::step].shape[0]),
                      sig=np.round(np.where(show, S_disp, np.nan)[::step, ::step].T, 2).tolist())
    far = cand[cand["r"] > 1.0 * rt]
    if len(far) > 4000:
        far = far.sample(4000, random_state=1)
    app["stars_x"] = far["x"].round(4).tolist(); app["stars_y"] = far["y"].round(4).tolist()
    app["tail_cmd"] = dict(bp_rp=tail_stars["bp_rp"].round(3).tolist()[:3000],
                           G=tail_stars["phot_g_mean_mag"].round(3).tolist()[:3000])
    inner_cmd = cand[cand["r"] < rt]
    if len(inner_cmd) > 3000:
        inner_cmd = inner_cmd.sample(3000, random_state=1)
    app["cluster_cmd"] = dict(bp_rp=inner_cmd["bp_rp"].round(3).tolist(),
                              G=inner_cmd["phot_g_mean_mag"].round(3).tolist())
    (OUT / f"{cid}.json").write_text(json.dumps(clean(app), allow_nan=False), encoding="utf-8")

    if make_plots:
        plot_cluster(cid, out, np.where(inside & (RR < R - 2.0 * s_pix * pix) & (RR > rt), S_disp, np.nan), R,
                     ctrl_maps, cand, tail_stars, inner_cmd, mids, med, wid)
    return out


def arrow(ax, pa, L, **kw):
    if pa is None or not np.isfinite(pa):
        return
    s, c = np.sin(np.radians(pa)), np.cos(np.radians(pa))
    ax.plot([-L * s, L * s], [-L * c, L * c], **kw)


def plot_cluster(cid, out, S, R, ctrl_maps, cand, tail_stars, inner_cmd, mids, med, wid):
    fig = plt.figure(figsize=(15, 5.6), dpi=130)
    ax = fig.add_subplot(1, 3, 1)
    im = ax.imshow(S.T, origin="lower", extent=[-R, R, -R, R], cmap="magma", vmin=-2, vmax=6)
    fig.colorbar(im, ax=ax, fraction=0.046, label="excess (sigma)")
    th = np.linspace(0, 2 * np.pi, 200)
    rt = out["r_t_deg"]
    ax.plot(rt * np.cos(th), rt * np.sin(th), c="#6ea8ff", lw=1, ls="--")
    L = 0.8 * R
    arrow(ax, out["pa_orbit"], L, c="#7fd6a6", lw=1.6, ls=":", label=f"orbit (Sun's motion removed) {out['pa_orbit']:.0f}°")
    arrow(ax, out["pa_gc"], 0.4 * R, c="#9fc4ff", lw=1.4, ls="-.", label=f"to Galactic Centre {out['pa_gc']:.0f}°")
    if out["tail_pa_all"] is not None:
        arrow(ax, out["tail_pa_all"], L, c="#ffc890", lw=1.8, label=f"measured axis {out['tail_pa_all']:.0f}°")
    ax.set_xlim(R, -R); ax.set_ylim(-R, R)
    ax.set_xlabel("ξ (deg, East ←)"); ax.set_ylabel("η (deg, North ↑)")
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title(f"{cid}: star excess map — verdict: {out['verdict']}", fontsize=9)

    ax = fig.add_subplot(1, 3, 2)
    names = ["cluster PM"] + [f"control {i + 1}" for i in range(len(ctrl_maps))]
    vals = [out["tail_sig"] or 0] + (out["zones"]["all"].get("control_sig") or [])
    cols = ["#ff9f40"] + ["#8a93a8"] * len(ctrl_maps)
    ax.barh(names[::-1], vals[::-1], color=cols[::-1])
    ax.axvline(3, c="k", ls="--", lw=0.8)
    ax.set_xlabel("how strongly stars line up along one axis (sigma)")
    ax.set_title("real sample vs. fake-PM control samples", fontsize=9)

    ax = fig.add_subplot(1, 3, 3)
    ax.scatter(inner_cmd["bp_rp"], inner_cmd["phot_g_mean_mag"], s=2, c="#8a93a8", alpha=0.4, label="inside r_t")
    if len(tail_stars):
        ax.scatter(tail_stars["bp_rp"], tail_stars["phot_g_mean_mag"], s=7, c="#ff7f0e",
                   label=f"in excess regions beyond 2 r_t (n={len(tail_stars)})")
    ax.plot(med, mids, c="#2f6fdf", lw=1)
    ax.plot(med - wid, mids, c="#2f6fdf", lw=0.6, ls=":"); ax.plot(med + wid, mids, c="#2f6fdf", lw=0.6, ls=":")
    ax.invert_yaxis(); ax.set_xlabel("BP − RP"); ax.set_ylabel("G"); ax.legend(fontsize=7)
    ax.set_title("colour–magnitude check", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / f"{cid}_tail_v2.png"); plt.close(fig)


def main():
    if "--verdicts-only" in sys.argv:
        reverdict(); print("verdicts re-applied"); return
    master = pd.read_csv(HERE / "catalogs" / "master_clusters.csv").set_index("id")
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    todo = only or all_field_ids()
    summary = []
    for cid in todo:
        try:
            r = analyze(cid, master.loc[cid].rename(cid), master_all=master)
            r = {k: v for k, v in r.items() if k not in ("cmd_ridge", "radial_profile", "zones", "masked_neighbours",
                                                          "shape_metrics")}
            summary.append(r)
            print(f"[{cid}] {r['shape']:<16s} {('WARNING ' if r['shape_warning'] else ''):8s}{r['verdict']:<40s} tail_sig={r['tail_sig']} ctrl_max={r['control_sig_max']} "
                  f"vs_ctrl={r['tail_sig_vs_controls']} PA={r['tail_pa_all']} orbit={r['pa_orbit']} dPA={r['dpa_orbit_all']} "
                  f"xt_sig={r['xt_sig']}", flush=True)
        except Exception:
            print(f"[{cid}] FAILED\n" + traceback.format_exc()[-800:], flush=True)
    write_summary()      # always summarise everything saved so far


if __name__ == "__main__":
    main()
