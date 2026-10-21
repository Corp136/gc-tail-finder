"""
STEP 3b - Plant fake tails to measure what we could have seen   [CODE][REPEAT]
=============================================================================
Plain idea: "we found no tail" only means something if we know how big a
tail we COULD have found. So for each cluster we take its real field, add a
known number of fake tail stars along the orbit (two opposite arms, like a
real tail), and run the same tail test. We repeat this for bigger and
bigger fake tails and record how many fake stars are needed before the test
catches the tail half of the time (N50).

This is a detection test, not a physics simulation: the fake stars only
have positions. They skip the colour/motion cuts because a real tail star
that passes those cuts is exactly what they stand for.

Output: results/injection_test.json, results/injection_test.csv
        (N50 per cluster, plus the detection fraction at each tail size)
"""
import json
import sys
import traceback
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import step3_tail_search as T

HERE = Path(__file__).parent
RES = HERE / "results"
N_GRID = [10, 20, 40, 80, 160, 320, 640, 1280]
REPEATS = 6


def fake_tail(n, pa_deg, rin, rout, width, rng):
    """n stars in two opposite arms along PA, spread evenly in radius
    between rin and rout (like a tail of constant density per unit length),
    with a Gaussian width across the tail."""
    side = rng.choice([-1.0, 1.0], size=n)
    r = rng.uniform(rin, rout, size=n)
    off = rng.normal(0.0, width, size=n)
    th = np.radians(pa_deg)
    ux, uy = np.sin(th), np.cos(th)          # along the tail (E, N)
    vx, vy = np.cos(th), -np.sin(th)         # across the tail
    x = side * r * ux + off * vx
    y = side * r * uy + off * vy
    return pd.DataFrame({"x": x, "y": y, "r": np.hypot(x, y)})


def detected(sig, csig):
    """Same 'tail' rule as step3's decide_verdict()."""
    cs = np.asarray(csig if csig else [0.0], float)
    cmax = cs.max()
    emp = (sig - cs.mean()) / max(cs.std(ddof=1) if len(cs) > 1 else 1.0, 0.5)
    noisy = cmax >= 3.0
    return bool(sig >= 3.0 and emp >= 3.0 and sig > cmax and (not noisy or sig >= 2.0 * cmax))


def run_cluster(cid, row, master):
    saved = json.loads((RES / "tails" / f"{cid}.json").read_text(encoding="utf-8"))
    zall = saved["zones"]["all"]
    if zall.get("sig") is None:
        return None
    csig = zall.get("control_sig") or []
    P = T.prepare(cid, row, master)
    a, b = P["zones"]["all"]
    width = max(0.5 * P["rt"], 0.05)
    # zlib.crc32, NOT hash(): Python randomises the hash of a str per process
    # (PYTHONHASHSEED is unset), which made this test irreproducible from one
    # run to the next. crc32 is stable for ever.
    rng = np.random.default_rng(zlib.crc32(cid.encode("utf-8")))
    frac = {}
    for n in N_GRID:
        hits = 0
        for _ in range(REPEATS):
            fk = fake_tail(n, row.pa_orbit_deg, a, b, width, rng)
            ok = fk["r"] < P["R"]
            for (_, mx, my, mr) in P["masks"]:
                ok &= np.hypot(fk["x"] - mx, fk["y"] - my) > mr
            both = pd.concat([P["cand"][["x", "y", "r"]], fk[ok]], ignore_index=True)
            H, lam, S = P["build"](both, P["s_pix"])
            sig, pa, _, _ = T.m2_mode(both["x"].to_numpy(), both["y"].to_numpy(), P["X"], P["Y"],
                                      lam, P["inside"], a, b)
            hits += detected(sig or 0.0, csig)
        frac[n] = hits / REPEATS
        if frac[n] == 1.0 and n >= 40:          # saturated: bigger tails are found too
            for m in N_GRID[N_GRID.index(n) + 1:]:
                frac[m] = 1.0
            break
    # N50 by interpolation in log(n)
    ns = np.array(N_GRID, float); fs = np.array([frac.get(n, np.nan) for n in N_GRID])
    n50 = None
    if np.nanmax(fs) >= 0.5:
        i = int(np.argmax(fs >= 0.5))
        if i == 0:
            n50 = float(ns[0])
        else:
            x0, x1, y0, y1 = np.log(ns[i - 1]), np.log(ns[i]), fs[i - 1], fs[i]
            n50 = float(np.exp(x0 + (0.5 - y0) * (x1 - x0) / max(y1 - y0, 1e-9)))
    n_in = saved.get("n_inside_rt", 0) - (saved.get("bg_inside_rt") or 0)
    tail_len = 2.0 * (b - a)
    already = saved["verdict"] == "tail"
    return dict(cluster=cid, verdict=saved["verdict"], already_detected=already,
                note=("real tail already detected: the limit only says the smallest tested size is enough"
                      if already else ""), zone_deg=[round(a, 3), round(b, 3)],
                width_deg=round(width, 3), detect_frac={str(k): v for k, v in frac.items()},
                N50=None if n50 is None else round(n50, 1),
                N50_per_deg=None if n50 is None else round(n50 / tail_len, 2),
                N50_vs_members=None if (n50 is None or n_in <= 0) else round(n50 / n_in, 4),
                n_members_inside_rt=round(float(n_in), 1))


def main():
    master = pd.read_csv(HERE / "catalogs" / "master_clusters.csv").set_index("id")
    todo = sys.argv[1:] or sorted(p.stem for p in (RES / "tails").glob("*.json"))
    out = []
    for cid in todo:
        try:
            s = json.loads((RES / "tails" / f"{cid}.json").read_text(encoding="utf-8"))
            if str(s.get("verdict", "")).startswith("unreliable"):
                continue
            r = run_cluster(cid, master.loc[cid].rename(cid), master)
            if r:
                out.append(r)
                print(f"[{cid}] N50={r['N50']}  ({r['N50_per_deg']} per deg of tail, "
                      f"{r['N50_vs_members']} of members)  fractions={r['detect_frac']}", flush=True)
        except Exception:
            print(f"[{cid}] FAILED\n" + traceback.format_exc()[-600:], flush=True)
    prev = {}
    f = RES / "injection_test.json"
    if f.exists() and sys.argv[1:]:
        prev = {d["cluster"]: d for d in json.loads(f.read_text(encoding="utf-8"))}
    for r in out:
        prev[r["cluster"]] = r
    rows = sorted(prev.values(), key=lambda d: d["cluster"])
    f.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    pd.DataFrame([{k: v for k, v in r.items() if k != "detect_frac"} for r in rows]).to_csv(
        RES / "injection_test.csv", index=False)


if __name__ == "__main__":
    main()
