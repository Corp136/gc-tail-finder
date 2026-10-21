"""
Clean, presentation-quality figures for the tail search   [CODE][REPEAT]
=======================================================================
  figures/maps/<cluster>.png       one readable tail map per cluster (63)
  figures/evidence/<cluster>.png   "is it real?" strip: fake-cluster test,
                                   colour check, how far out the stars go
  figures/method/*.png             step-by-step pictures of HOW tails are
                                   found, using Pal 5 as the worked example
                                   (used in the slide deck)

The app's "Map gallery" and "Each cluster" views show these files, and the
slide deck uses them, so everything looks the same everywhere.
Run after step 3:  python make_tail_figures.py   (about 5 minutes)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyArrowPatch

import step3_tail_search as T
import step3b_injection_test as INJ

HERE = Path(__file__).parent
RES = HERE / "results"
FIG = HERE / "figures"
for sub in ("maps", "thumbs", "evidence", "method"):
    (FIG / sub).mkdir(parents=True, exist_ok=True)

BG, PANEL, INK, DIM, FAINT = "#0b1020", "#111a2e", "#e9edf6", "#a3aec4", "#5f6b86"
WARM, WARM2, COOL, COOL2, GREEN, RED = "#f4a862", "#ffc890", "#6ea8ff", "#a6ccff", "#7fd6a6", "#ff8a8a"
# shape labels from step3.shape_label (2026-10-21); the fake clusters only add a warning
VCOL = {"S": "#ff6a3d", "two": "#ff9a3c", "one": "#ffe45c", "halo": COOL, "patchy": "#c9a7ff", "none": "#8a93a8"}
VLAB = {"S": "S-shaped tail", "two": "two-sided tail", "one": "one-sided tail", "halo": "round halo",
        "patchy": "patchy", "none": "nothing visible"}
SHAPE_KEY = {"S-shaped tail": "S", "two-sided tail": "two", "one-sided tail": "one", "round halo": "halo",
             "patchy": "patchy", "nothing visible": "none"}
COMMON = {"NGC104": "47 Tuc", "NGC5139": "ω Cen", "NGC5272": "M3", "NGC5904": "M5", "NGC6121": "M4", "NGC6341": "M92",
          "NGC6656": "M22", "NGC6809": "M55", "NGC7078": "M15", "NGC7089": "M2", "NGC5024": "M53", "NGC6266": "M62",
          "NGC6273": "M19", "NGC4590": "M68", "NGC7099": "M30", "NGC1904": "M79", "NGC6205": "M13", "NGC6218": "M12",
          "NGC6254": "M10", "NGC6171": "M107", "NGC6093": "M80", "NGC6981": "M72", "NGC6864": "M75", "Pal5": "Palomar 5"}

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG, "text.color": INK,
    "axes.edgecolor": "#2a3554", "axes.labelcolor": DIM, "xtick.color": DIM, "ytick.color": DIM,
    "font.family": "DejaVu Sans", "font.size": 11, "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.titlecolor": INK, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 150,
    "savefig.bbox": "tight", "legend.frameon": False, "legend.labelcolor": DIM,
})
# dark-to-bright map colours; anything below 1 sigma is shown as plain background
MAPCMAP = LinearSegmentedColormap.from_list("tail", ["#1a1240", "#4f127b", "#812581", "#b5367a", "#e55064",
                                                     "#fb8761", "#fec287", "#fcfdbf"])
MAPCMAP.set_under(BG); MAPCMAP.set_bad(BG)


def cat(d):
    return SHAPE_KEY.get(d.get("shape"), "none")


def pretty(cid):
    if cid in COMMON:
        return f"{cid.replace('NGC', 'NGC ')}  ·  {COMMON[cid]}" if cid != "Pal5" else "Palomar 5"
    return cid.replace("NGC", "NGC ").replace("Pal", "Pal ").replace("Ter", "Terzan ")


def arrow(ax, pa, length, color, label, both=False, lw=2.2, ls="-", text_at=1.08):
    s, c = np.sin(np.radians(pa)), np.cos(np.radians(pa))
    start = (-length * s, -length * c) if both else (0.0, 0.0)
    ax.add_patch(FancyArrowPatch(start, (length * s, length * c), arrowstyle="-|>" if not both else "<|-|>",
                                 mutation_scale=16, color=color, lw=lw, linestyle=ls, zorder=6))
    if label:
        ax.text(text_at * length * s, text_at * length * c, label, color=color, fontsize=10, ha="center", va="center",
                fontweight="bold", zorder=7, bbox=dict(boxstyle="round,pad=0.2", fc=BG, ec="none", alpha=0.75))


def draw_map(ax, d, row, title=True, small=False):
    R = d["map"]["extent"]
    sig = np.array(d["map"]["sig"], dtype=float)
    im = ax.imshow(np.ma.masked_invalid(sig), origin="lower", extent=[-R, R, -R, R], cmap=MAPCMAP, vmin=1.0,
                   vmax=6.0, interpolation="bilinear", zorder=1)
    rt = d["r_t_deg"]
    ax.add_patch(Circle((0, 0), R, fill=False, ec="#2a3554", lw=1.2, zorder=2))
    ax.add_patch(Circle((0, 0), rt, fc="#141c30", ec=COOL2, lw=1.2, ls="--", zorder=3))
    if not small:
        ax.text(0, -rt - 0.06 * R, "cluster\n(hidden)", color=COOL2, fontsize=8.5, ha="center", va="top", zorder=4)
    for nb in d.get("masked_neighbours") or []:
        ax.add_patch(Circle((nb["x"], nb["y"]), nb["r"], fc="#141c30", ec="#5f6b86", lw=0.8, zorder=3))
        if not small:
            ax.text(nb["x"], nb["y"], COMMON.get(nb["id"], nb["id"].replace("NGC", "NGC ")), color=FAINT, fontsize=7.5, ha="center", va="center", zorder=4)
    L = 0.78 * R
    arrow(ax, row["pa_orbit_deg"], L, GREEN, None if small else "orbit →", lw=2.0, ls=(0, (4, 2)))
    arrow(ax, row["pa_gc_deg"], 0.45 * R, COOL, None if small else "to Galactic\nCentre", lw=1.8)
    c = cat(d)
    m1 = (d.get("shape_metrics") or {}).get("real", {}).get("m1_pa")
    if c == "one" and m1 is not None:          # one-sided: a line from the centre towards the heavier side
        s_, c_ = np.sin(np.radians(m1)), np.cos(np.radians(m1))
        ax.plot([0, 0.95 * R * s_], [0, 0.95 * R * c_], color=WARM2, lw=2.6 if not small else 2, alpha=0.95, zorder=5,
                solid_capstyle="round")
    if d.get("tail_pa_all") is not None and c in ("two", "S"):
        s_, c_ = np.sin(np.radians(d["tail_pa_all"])), np.cos(np.radians(d["tail_pa_all"]))
        ax.plot([-0.95 * R * s_, 0.95 * R * s_], [-0.95 * R * c_, 0.95 * R * c_], color=WARM2, lw=2.6 if not small else 2,
                alpha=0.95, zorder=5, solid_capstyle="round")
        if not small:
            ax.text(-0.95 * R * s_, -0.95 * R * c_, " tail axis ", color=BG, fontsize=9, fontweight="bold", ha="center",
                    va="center", zorder=8, bbox=dict(boxstyle="round,pad=0.25", fc=WARM2, ec="none"))
    ax.set_xlim(R * 1.02, -R * 1.02); ax.set_ylim(-R * 1.02, R * 1.02); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if not small:
        # compass + scale bar
        ox, oy, ln = -0.86 * R, 0.70 * R, 0.2 * R       # compass in the top-right corner (x axis is flipped)
        ax.annotate("", xy=(ox, oy + ln), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color=DIM, lw=1.2))
        ax.annotate("", xy=(ox + ln, oy), xytext=(ox, oy), arrowprops=dict(arrowstyle="-|>", color=DIM, lw=1.2))
        ax.text(ox, oy + ln * 1.25, "N", color=DIM, fontsize=9.5, ha="center", va="bottom")
        ax.text(ox + ln * 1.15, oy, "E", color=DIM, fontsize=9.5, ha="right", va="center")
        bar = 1.0 if R >= 3 else 0.5
        ax.plot([0.92 * R, 0.92 * R - bar], [-0.93 * R, -0.93 * R], color=DIM, lw=2)
        ax.text(0.92 * R - bar / 2, -0.88 * R, f"{bar:g}°", color=DIM, fontsize=9, ha="center")
    if title:
        ax.set_title(pretty(d["cluster"]), loc="left", fontsize=15 if not small else 11, pad=22 if not small else 6)
        ax.text(0.0, 1.0, VLAB[c] + ("   ⚠ warning" if d.get("shape_warning") else ""), transform=ax.transAxes,
                color=VCOL[c], fontsize=11 if not small else 9, fontweight="bold", va="bottom", ha="left")
    return im


def map_png(cid, master):
    d = json.loads((RES / "tails" / f"{cid}.json").read_text(encoding="utf-8"))
    row = master.loc[cid]
    fig, ax = plt.subplots(figsize=(6.2, 6.6))
    im = draw_map(ax, d, row)
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.04, pad=0.03, extend="min")
    cb.set_label("how many more cluster-like stars than expected  (σ above background)", color=DIM, fontsize=9.5)
    cb.ax.tick_params(colors=DIM, labelsize=9); cb.outline.set_edgecolor("#2a3554")
    fig.savefig(FIG / "maps" / f"{cid}.png"); plt.close(fig)


def thumb_png(cid, master):
    """Small, label-free version of the map for the gallery and the table."""
    d = json.loads((RES / "tails" / f"{cid}.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    draw_map(ax, d, master.loc[cid], title=False, small=True)
    fig.savefig(FIG / "thumbs" / f"{cid}.png", dpi=110, pad_inches=0.02); plt.close(fig)


def evidence_png(cid):
    d = json.loads((RES / "tails" / f"{cid}.json").read_text(encoding="utf-8"))
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), gridspec_kw=dict(wspace=0.32))
    # (1) real vs fakes
    ax = axes[0]
    cs = (d.get("zones", {}).get("all", {}) or {}).get("control_sig") or []
    vals = [d.get("tail_sig") or 0.0] + list(cs)
    labs = ["the real cluster"] + [f"fake cluster {i + 1}" for i in range(len(cs))]
    y = np.arange(len(vals))[::-1]
    ax.barh(y, vals, color=[WARM] + ["#3a4664"] * len(cs), height=0.7)
    ax.axvline(3, color=DIM, ls="--", lw=1); ax.text(3.05, len(vals) - 0.4, "detection bar (3σ)", color=DIM, fontsize=9)
    ax.set_yticks(y, labs, fontsize=9.5); ax.set_xlabel("strength of a two-sided pattern (σ)")
    ax.set_title("1 · Do the 8 fake clusters show it too? (warning check)", loc="left", fontsize=12)
    ax.set_xlim(0, max(4.2, max(vals) * 1.15))
    # (2) colours
    ax = axes[1]
    cc, tc, rg = d["cluster_cmd"], d["tail_cmd"], d.get("cmd_ridge") or {}
    ax.scatter(cc["bp_rp"], cc["G"], s=3, color="#4a5676", alpha=0.6, lw=0, label="stars inside the cluster")
    if rg.get("G"):
        G, col, w = np.array(rg["G"]), np.array(rg["color"]), np.array(rg["width"])
        ax.fill_betweenx(G, col - w, col + w, color=COOL, alpha=0.15, lw=0, label="cluster sequence (accepted band)")
    ax.scatter(tc["bp_rp"], tc["G"], s=12, color=WARM2, lw=0, label=f"extra stars outside ({len(tc['G'])})")
    ax.invert_yaxis(); ax.set_xlabel("colour  (bluer ← BP−RP → redder)"); ax.set_ylabel("brightness  G  (fainter ↓)")
    ax.set_title("2 · Same kind of stars as the cluster?", loc="left", fontsize=12)
    ax.legend(fontsize=8.5, loc="upper right", markerscale=1.5)
    # (3) how far out
    ax = axes[2]
    p = [q for q in (d.get("radial_profile") or []) if q["dens_excess"] > 0]
    if p:
        x = [q["r_over_rt"] for q in p]; yv = [q["dens_excess"] for q in p]; e = [q["dens_err"] for q in p]
        ax.errorbar(x, yv, yerr=e, fmt="o-", color=COOL2, ms=5, lw=1.3, ecolor="#4a5676", capsize=2)
        ax.set_xscale("log"); ax.set_yscale("log")
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator
        ticks = [t for t in (0.2, 0.3, 0.5, 1, 2, 3, 5, 10, 20) if min(x) * 0.8 <= t <= max(x) * 1.2]
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_major_formatter(FixedFormatter([f"{t:g}" for t in ticks]))
        ax.xaxis.set_minor_locator(NullLocator())
    ax.axvline(1, color=WARM, ls="--", lw=1.2); ax.text(1.05, 0.95, "tidal\nboundary", transform=ax.get_xaxis_transform(),
                                                         color=WARM, fontsize=9, va="top")
    ax.set_xlabel("distance from centre  (in tidal radii)"); ax.set_ylabel("extra stars per square degree")
    ax.set_title("3 · How far out do extra stars reach?", loc="left", fontsize=12)
    fig.savefig(FIG / "evidence" / f"{cid}.png"); plt.close(fig)


# ---------------------------------------------------------------- method figures (Pal 5)
def method_figures(master):
    cid = "Pal5"; row = master.loc[cid]
    raw = pd.read_csv(T.field_file(cid, "_field.csv.gz"))
    P = T.prepare(cid, row, master)
    df, R, rt, d_kpc, sig0, pm0 = P["df"], P["R"], P["rt"], P["d"], P["sig0"], P["pm0"]
    base = T.plx_select(df, d_kpc); inpm = T.pm_select(df, pm0, d_kpc, sig0)
    incmd = T.cmd_select(df, P["mids"], P["med"], P["wid"])
    cand = P["cand"]
    raw["x"], raw["y"] = T.gnomonic(raw["ra"].to_numpy(), raw["dec"].to_numpy(), row.ra, row.dec)
    counts = {"downloaded from Gaia": len(raw), "good measurements": len(df), "right distance": int(base.sum()),
              "moves like the cluster": int((base & inpm).sum()), "right colour & brightness": int((base & inpm & incmd).sum())}
    (FIG / "method" / "funnel_pal5.json").write_text(json.dumps(counts), encoding="utf-8")

    def sky(ax, x, y, s=1.0, c=DIM, a=0.6):
        ax.scatter(x, y, s=s, color=c, alpha=a, lw=0)
        ax.add_patch(Circle((0, 0), R, fill=False, ec="#2a3554", lw=1))
        ax.set_xlim(R, -R); ax.set_ylim(-R, R); ax.set_aspect("equal")
        ax.set_xlabel("degrees east ←"); ax.set_ylabel("degrees north")

    # 1. the haystack
    fig, ax = plt.subplots(figsize=(6, 6))
    sky(ax, raw["x"], raw["y"], s=1.2, c="#8f9bb8", a=0.55)
    ax.set_title(f"Everything Gaia sent: {len(raw):,} stars", loc="left")
    fig.savefig(FIG / "method" / "01_haystack.png"); plt.close(fig)

    # 2. proper-motion diagram
    fig, ax = plt.subplots(figsize=(6, 6))
    sel = base & inpm
    ax.scatter(df["pmra"], df["pmdec"], s=1.5, color="#4a5676", alpha=0.5, lw=0, label="other stars")
    ax.scatter(df.loc[sel, "pmra"], df.loc[sel, "pmdec"], s=3, color=WARM2, alpha=0.8, lw=0, label="move like Pal 5")
    ax.plot(pm0[0], pm0[1], "+", color=INK, ms=16, mew=2)
    ax.set_xlabel("sideways motion east–west  (mas/yr)"); ax.set_ylabel("sideways motion north–south  (mas/yr)")
    ax.set_title("Motion across the sky", loc="left"); ax.legend(loc="lower left", markerscale=4, fontsize=10)
    ax.set_aspect("equal")
    fig.savefig(FIG / "method" / "02_motion.png"); plt.close(fig)

    # 3. colour–magnitude diagram
    fig, ax = plt.subplots(figsize=(6, 6))
    s2 = df[base & inpm]
    ax.scatter(s2["bp_rp"], s2["phot_g_mean_mag"], s=4, color="#4a5676", alpha=0.7, lw=0, label="moving like Pal 5")
    G, col, w = P["mids"], P["med"], P["wid"]
    ax.fill_betweenx(G, col - w, col + w, color=COOL, alpha=0.22, lw=0, label="Pal 5's own sequence")
    ax.scatter(cand["bp_rp"], cand["phot_g_mean_mag"], s=5, color=WARM2, lw=0, label="kept")
    ax.invert_yaxis(); ax.set_xlim(-0.2, 2.2)
    ax.set_xlabel("colour  (bluer ← BP−RP → redder)"); ax.set_ylabel("brightness  G  (fainter ↓)")
    ax.set_title("Colour and brightness", loc="left"); ax.legend(loc="lower left", markerscale=3, fontsize=10)
    fig.savefig(FIG / "method" / "03_colour.png"); plt.close(fig)

    # 4. candidates on the sky
    fig, ax = plt.subplots(figsize=(6, 6))
    far = cand[cand["r"] > rt]
    sky(ax, far["x"], far["y"], s=6, c=WARM2, a=0.85)
    ax.add_patch(Circle((0, 0), rt, fc="#141c30", ec=COOL2, ls="--", lw=1.2))
    ax.set_title(f"What's left: {len(cand):,} stars. See the tail?", loc="left")
    fig.savefig(FIG / "method" / "04_candidates.png"); plt.close(fig)

    # 5. background removal
    s_pix = P["s_pix"]
    H, lam, S = P["build"](cand, s_pix)
    disp = P["inside"] & (P["RR"] > rt)
    S2, _, _ = T.significance_map(H * disp, lam * disp, s_pix)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2))
    ext = [-R, R, -R, R]
    sm = gaussian_filter(H * disp, s_pix)
    for ax, img, t, cmap, vmin, vmax in [
            (axes[0], np.where(disp, sm, np.nan).T, "A · smoothed star counts", "viridis", None, None),
            (axes[1], np.where(P["inside"], gaussian_filter(lam, s_pix), np.nan).T, "B · smooth background (fitted)", "viridis", None, None),
            (axes[2], np.where(disp, S2, np.nan).T, "C = A − B  (in σ)", MAPCMAP, 1, 6)]:
        im = ax.imshow(np.ma.masked_invalid(img), origin="lower", extent=ext, cmap=cmap, vmin=vmin if vmin else np.nanpercentile(img, 2),
                       vmax=vmax if vmax else np.nanpercentile(img, 99.5), interpolation="bilinear")
        ax.add_patch(Circle((0, 0), rt, fc="#141c30", ec=COOL2, ls="--", lw=1))
        ax.set_xlim(R, -R); ax.set_ylim(-R, R); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.savefig(FIG / "method" / "05_background.png"); plt.close(fig)

    # 6. two-sided test: excess stars per direction
    a, b = P["zones"]["all"]
    xs, ys = cand["x"].to_numpy(), cand["y"].to_numpy()
    r = np.hypot(xs, ys); m = (r >= a) & (r < b)
    th = np.degrees(np.arctan2(xs[m], ys[m])) % 360
    X, Y = P["X"], P["Y"]; RR = P["RR"]; pm_ = P["inside"] & (RR >= a) & (RR < b)
    thp = np.degrees(np.arctan2(X[pm_], Y[pm_])) % 360
    edges = np.arange(0, 361, 20)
    obs, _ = np.histogram(th, bins=edges)
    exp, _ = np.histogram(thp, bins=edges, weights=lam[pm_])
    exc = obs - exp
    d = json.loads((RES / "tails" / f"{cid}.json").read_text(encoding="utf-8"))
    fig = plt.figure(figsize=(6.2, 6.2)); ax = fig.add_subplot(projection="polar")
    ax.set_facecolor(BG); ax.set_theta_zero_location("N"); ax.set_theta_direction(1)
    cen = np.radians(edges[:-1] + 10)
    ax.bar(cen, np.clip(exc, 0, None), width=np.radians(18), color=WARM, alpha=0.9)
    ax.bar(cen, np.clip(exc, None, 0), width=np.radians(18), color="#3a4664", alpha=0.9)
    pa = d["tail_pa_all"]
    for p_ in (pa, pa + 180):
        ax.plot([np.radians(p_)] * 2, [0, max(exc.max(), 1) * 1.05], color=WARM2, lw=2)
    ax.set_title("Extra stars in each direction around Pal 5\n(N up, E left; orange = more than expected)", fontsize=11, pad=16)
    ax.tick_params(colors=DIM); ax.grid(color="#2a3554")
    fig.savefig(FIG / "method" / "06_two_sided.png"); plt.close(fig)

    # 7. real vs fake clusters (maps)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    cs = d["zones"]["all"]["control_sig"]
    for i, (ax, smp, lab) in enumerate(zip(axes, [cand] + P["controls"][:3],
                                           [f"REAL Pal 5\n{d['tail_sig']:.1f}σ"] + [f"fake cluster {k + 1}\n{cs[k]:.1f}σ" for k in range(3)])):
        Hc, lc, _ = P["build"](smp, s_pix)
        Sc, _, _ = T.significance_map(Hc * disp, lc * disp, s_pix)
        ax.imshow(np.ma.masked_invalid(np.where(disp, Sc, np.nan).T), origin="lower", extent=ext, cmap=MAPCMAP,
                  vmin=1, vmax=6, interpolation="bilinear")
        ax.add_patch(Circle((0, 0), rt, fc="#141c30", ec=COOL2, ls="--", lw=1))
        ax.add_patch(Circle((0, 0), R, fill=False, ec="#2a3554", lw=1))
        ax.set_xlim(R, -R); ax.set_ylim(-R, R); ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(lab, color=WARM2 if i == 0 else DIM, fontsize=13)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.savefig(FIG / "method" / "07_fakes.png"); plt.close(fig)

    # 8. fake-tail planting on M68 (no tail of its own) + detection curves
    cid2 = "NGC4590"; row2 = master.loc[cid2]
    P2 = T.prepare(cid2, row2, master)
    a2, b2 = P2["zones"]["all"]
    rng = np.random.default_rng(3)
    fk = INJ.fake_tail(80, row2["pa_orbit_deg"], a2, b2, max(0.5 * P2["rt"], 0.05), rng)
    both = pd.concat([P2["cand"][["x", "y", "r"]], fk[fk["r"] < P2["R"]]], ignore_index=True)
    disp2 = P2["inside"] & (P2["RR"] > P2["rt"])
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.0), gridspec_kw=dict(width_ratios=[1, 1, 1.25]))
    for ax, smp, t in [(axes[0], P2["cand"], "M68 as observed"), (axes[1], both, "M68 + 80 planted tail stars")]:
        Hc, lc, _ = P2["build"](smp, P2["s_pix"])
        Sc, _, _ = T.significance_map(Hc * disp2, lc * disp2, P2["s_pix"])
        R2 = P2["R"]
        ax.imshow(np.ma.masked_invalid(np.where(disp2, Sc, np.nan).T), origin="lower", extent=[-R2, R2, -R2, R2],
                  cmap=MAPCMAP, vmin=1, vmax=6, interpolation="bilinear")
        ax.add_patch(Circle((0, 0), P2["rt"], fc="#141c30", ec=COOL2, ls="--", lw=1))
        ax.set_xlim(R2, -R2); ax.set_ylim(-R2, R2); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(t, loc="left")
        for sp in ax.spines.values():
            sp.set_visible(False)
    ax = axes[2]
    inj = json.loads((RES / "injection_test.json").read_text(encoding="utf-8"))
    pick = {"NGC4590": "M68", "NGC5272": "M3", "NGC288": "NGC 288", "NGC104": "47 Tuc", "NGC2419": "NGC 2419"}
    cols = [WARM2, COOL2, GREEN, "#d7a8ff", "#8a93a8"]
    for (k, lab), cc in zip(pick.items(), cols):
        e = next((q for q in inj if q["cluster"] == k), None)
        if not e:
            continue
        xs_ = sorted(int(n) for n in e["detect_frac"]); ys_ = [100 * e["detect_frac"][str(n)] for n in xs_]
        ax.plot(xs_, ys_, "o-", color=cc, lw=2, ms=5, label=lab)
    ax.axhline(50, color=DIM, ls="--", lw=1); ax.text(11, 53, "caught half the time", color=DIM, fontsize=9)
    ax.set_xscale("log"); ax.set_xlabel("number of planted tail stars"); ax.set_ylabel("how often we catch it (%)")
    ax.set_title("How big must a tail be to be caught?", loc="left"); ax.legend(fontsize=9.5, loc="lower right")
    fig.savefig(FIG / "method" / "08_fake_tails.png"); plt.close(fig)

    # 9. pitfall: NGC 5053 - its neighbour M53 (1 deg away, same motion & distance) passes every cut
    cid3 = "NGC5053"; row3 = master.loc[cid3]
    P3 = T.prepare(cid3, row3, None)                   # no masks at all
    c3 = P3["cand"]; R3 = P3["R"]
    m53 = master.loc["NGC5024"]
    mx, my = T.gnomonic(np.array([m53["ra"]]), np.array([m53["dec"]]), row3["ra"], row3["dec"])
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.6))
    for ax, masked in [(axes[0], False), (axes[1], True)]:
        keep = np.ones(len(c3), bool)
        if masked:
            keep = np.hypot(c3["x"] - mx[0], c3["y"] - my[0]) > m53["r_t_deg"]
        far = c3[keep & (c3["r"] > P3["rt"])]
        ax.scatter(far["x"], far["y"], s=5, color=WARM2, alpha=0.8, lw=0)
        ax.add_patch(Circle((0, 0), R3, fill=False, ec="#2a3554", lw=1))
        ax.add_patch(Circle((0, 0), P3["rt"], fc="#141c30", ec=COOL2, ls="--", lw=1.2))
        ax.add_patch(Circle((mx[0], my[0]), m53["r_t_deg"], fc="#141c30" if masked else "none",
                            ec=FAINT if masked else RED, lw=1.6, ls="-" if masked else "--"))
        ax.text(mx[0], my[0] + m53["r_t_deg"] + 0.15, "M53", color=RED if not masked else DIM, ha="center", fontsize=12, fontweight="bold")
        ax.text(0, -P3["rt"] - 0.25, "NGC 5053", color=COOL2, ha="center", fontsize=11)
        ax.set_xlim(R3, -R3); ax.set_ylim(-R3, R3); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title("Before: M53's stars look like a huge 'tail' (41σ)" if not masked else "After: M53 masked — nothing left (0.9σ)",
                     loc="left", color=RED if not masked else GREEN, fontsize=12)
    fig.savefig(FIG / "method" / "09_mask_trap.png"); plt.close(fig)
    print("method figures done:", counts)


def main():
    master = pd.read_csv(HERE / "catalogs" / "master_clusters.csv").set_index("id")
    if sys.argv[1:] == ["--method"]:
        method_figures(master); return
    ids = sys.argv[1:] or sorted(p.stem for p in (RES / "tails").glob("*.json"))
    for cid in ids:
        map_png(cid, master)
        thumb_png(cid, master)
        evidence_png(cid)
    print(f"{len(ids)} maps + evidence strips written")
    if not sys.argv[1:]:
        method_figures(master)


if __name__ == "__main__":
    main()
