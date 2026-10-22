"""
STEP 2 - Download a wide patch of Gaia DR3 sky around every cluster   [CODE][REPEAT]
=================================================================================
Plain idea: tails live FAR outside the cluster (degrees away), so for each
cluster we ask Gaia for every star in a wide circle that (a) moves roughly
like the cluster and (b) is brighter than G = 20.5. Nothing else is filtered
on the server - all the careful cuts happen later on our own computer,
where we can change them without downloading again.

Why this is fast (the "double-check the query" part):
  * Server: GAVO's mirror of Gaia DR3 (table gaia.dr3lite). We verified it
    returns the IDENTICAL stars and numbers as ESA's archive
    (verify_mirror.py: values equal to 1e-7; the only differences were
    stars on the edge of a PM box whose centre we had since updated).
  * Sky tiles instead of circles: every Gaia source_id secretly contains the
    number of the HEALPix sky tile it sits in (source_id // 2^35 = level-12
    tile). Asking for "source_id BETWEEN a AND b" reads one contiguous block
    of the database, which is ~20x faster than CONTAINS(POINT, CIRCLE)
    (12 s vs 254 s for the same Pal 5 patch). We download the tiles that
    cover the circle, then cut the exact circle ourselves.

The ADQL sent for each chunk of tiles looks like:
    SELECT <columns> FROM gaia.dr3lite
    WHERE ((source_id BETWEEN a1 AND b1) OR (source_id BETWEEN a2 AND b2) ...)
      AND pmra  BETWEEN pmra0 - box  AND pmra0 + box
      AND pmdec BETWEEN pmdec0 - box AND pmdec0 + box
      AND phot_g_mean_mag < 20.5
(the ESA-archive equivalent is the same with FROM gaiadr3.gaia_source)

Safe to stop and restart at any time: every chunk is saved as it arrives
and never downloaded twice.

Output: gaia_fields/<cluster>_field.csv.gz  (+ per-chunk cache in gaia_fields/<cluster>/)

Switches that need NO network (work-queue Q15, Gaia DR4 readiness):
    --check                  the dr3 defaults in this file still match all 63 saved
                             field plans, so step 2 will not re-download anything
    --show-query=<cluster>   print the ADQL that would be sent, and stop
    --release=<name>         dr3 (default), dr3-esa, or dr4. See RELEASES below;
                             the dr4 row is a GUESS until DR4 is actually out.
    --all                    full census: every master-table cluster not yet downloaded,
                             written to ~/GaiaData/gaia_fields (or $TIDAL_EXTRA_FIELDS)
    --v3                     the ideal search sizes (plan_search_size.py ->
                             catalogs/field_plan_v3.csv): every "v3" field, whole, with its own
                             radius, motion window, tile level and tiles per request, written
                             to ~/GaiaData/fields_v3 (or $TIDAL_FIELDS_V3)

Since 2026-10-23 this file needs no astropy: Smart App Control on this PC blocks part of
astropy, which also takes astropy_healpix and pyvo with it. The sky tiles come from
skymath.py (checked against Gaia's own tile numbers by check_skymath.py) and the queries
are plain HTTP POSTs to the server's synchronous TAP endpoint, answered as CSV.
"""
import json
import socket
import sys
import time
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

socket.setdefaulttimeout(900)          # a dead connection must fail, not hang

import io

import numpy as np
import pandas as pd
import requests

import skymath

HERE = Path(__file__).parent
FIELDS = HERE / "gaia_fields"
# Full census (2026-10-20): fields for the 102 clusters beyond the first 63 are ~3-4 GB
# compressed (and ~10 GB of raw chunks), too much for the synced OneDrive folder and for
# GitHub. With --all they go to a local, unsynced folder instead; step 3 reads both places.
EXTRA_FIELDS = Path(__import__("os").environ.get("TIDAL_EXTRA_FIELDS", str(Path.home() / "GaiaData" / "gaia_fields")))
FIELDS_V3 = Path(__import__("os").environ.get("TIDAL_FIELDS_V3", str(Path.home() / "GaiaData" / "fields_v3")))
ALL = "--all" in sys.argv
V3 = "--v3" in sys.argv
if ALL:
    FIELDS = EXTRA_FIELDS
if V3:
    FIELDS = FIELDS_V3
MASTER = HERE / "catalogs" / "master_clusters.csv"
LOG = FIELDS / "query_log.txt"

# ------------------------------------------------------- which Gaia release to ask
# Work-queue Q15 (2026-10-06). The server, the table name and the column list are the
# ONLY things that change between Gaia releases, so they live in one place and are
# chosen with --release=<name>. The default is "dr3" and it must stay byte-identical
# to what the 63 committed fields were downloaded with: `--check` proves that against
# gaia_fields/<cluster>_field.json, which records the table and server actually used.
#
# The dr4 row is a BEST GUESS, not a verified fact: the DR4 table name and its exact
# column list cannot be checked from this machine (every Gaia and CDS host is blocked
# by the egress proxy, re-checked 2026-10-06). On DR4 day, read the release
# documentation, fix this row, and run `--show-query <cluster>` to look at the ADQL
# before downloading anything. See DR4_CHECKLIST.md.
_COLS_DR3 = ("source_id, ra, dec, pmra, pmdec, pmra_error, pmdec_error, parallax, parallax_error, "
             "phot_g_mean_mag, phot_bp_mean_mag, phot_rp_mean_mag, phot_bp_rp_excess_factor, "
             "ruwe, astrometric_excess_noise, radial_velocity, radial_velocity_error")
GAVO_TAP = "https://dc.zah.uni-heidelberg.de/tap"
ESA_TAP = "https://gea.esac.esa.int/tap-server/tap"
RELEASES = {
    # what the whole project was built on - do not change this row
    "dr3": dict(tap=GAVO_TAP, table="gaia.dr3lite", cols=_COLS_DR3,
                note="GAVO's DR3 mirror, verified star-by-star against ESA (verify_mirror.py)"),
    # the same data straight from ESA; slower, but no mirror to trust
    "dr3-esa": dict(tap=ESA_TAP, table="gaiadr3.gaia_source", cols=_COLS_DR3,
                    note="ESA's own DR3 table; same stars, ~20x slower on wide fields"),
    # UNVERIFIED - see the comment above
    "dr4": dict(tap=ESA_TAP, table="gaiadr4.gaia_source", cols=_COLS_DR3,
                note="GUESS: table name and column list NOT verified. DR4 is due 2 Dec 2026"),
}
RELEASE = "dr3"
for _a in sys.argv[1:]:      # --release=dr4 : ask a different Gaia release
    if _a.startswith("--release="):
        RELEASE = _a.split("=", 1)[1]
if RELEASE not in RELEASES:
    raise SystemExit(f"unknown --release={RELEASE}. Known: {', '.join(RELEASES)}")
TAP_URL = RELEASES[RELEASE]["tap"]
TABLE = RELEASES[RELEASE]["table"]
LEVEL = 6                    # HEALPix level of the tiles we request (0.84 deg^2 each)
for _a in sys.argv[1:]:      # --level=8 : 16x smaller tiles, for bulge fields whose level-6 tiles time out
    if _a.startswith("--level="):
        LEVEL = int(_a.split("=", 1)[1])
TILES_PER_QUERY = 12         # ~10 deg^2 per request keeps each answer small
for _a in sys.argv[1:]:      # --tiles N : smaller requests for very crowded fields
    if _a.startswith("--tiles="):
        TILES_PER_QUERY = int(_a.split("=", 1)[1])
G_LIMIT = 20.5
WORKERS = 3                  # clusters downloaded at the same time
SYNC = "--sync" in sys.argv  # kept so old command lines still work; every query is synchronous now
# --skip-failed: after 2 failed tries, give up on that request and record its
# sky tiles as MISSING (step 3 then masks them). Used for 47 Tuc, whose field
# overlaps the Small Magellanic Cloud: those few tiles hold millions of stars
# and time out on the server, and they would be masked anyway.
SKIP_FAILED = "--skip-failed" in sys.argv

COLS = RELEASES[RELEASE]["cols"]

_lock = threading.Lock()


def log(msg):
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    with _lock:
        print(line, flush=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def targets():
    m = pd.read_csv(MASTER)
    if V3:
        plan = pd.read_csv(HERE / "catalogs" / "field_plan_v3.csv")
        plan = plan[plan["source"] == "v3"][["id", "radius_deg", "pm_box", "level", "tiles_per_query", "expected_stars"]]
        t = m.drop(columns=["field_radius_deg", "pm_box"]).merge(plan, on="id")
        t = t.rename(columns={"radius_deg": "field_radius_deg"})
        return t.sort_values("expected_stars")            # small fields first
    if ALL:
        # every cluster in the master table that is not already in the first 63 fields
        done = {p.name.replace("_field.json", "") for p in (HERE / "gaia_fields").glob("*_field.json")}
        return m[~m["id"].isin(done)]
    skip = m["feasibility"].str.startswith("not feasible")
    own = m[m["own24"] & ~skip]
    cal = m[m["calibrator"] & ~m["own24"]]
    extra = m[(m["feasibility"] == "good") & (m["R_sun"] < 35) & ~m["own24"] & ~m["calibrator"]]
    # own clusters that are "hard" still get queried (smaller circle), and
    # NGC 2419 (88 kpc) too - the result may be "nothing visible", which is
    # itself a data point.
    order = pd.concat([cal, own, extra]).drop_duplicates("id")
    return order


def tile_ranges(ra0, dec0, radius, level=None):
    return np.sort(skymath.cone_tiles(LEVEL if level is None else level, ra0, dec0, radius))


def run_sync(query, maxrec=5_000_000):
    """One synchronous TAP query, answered as CSV (no pyvo/astropy needed)."""
    r = requests.post(f"{TAP_URL}/sync", timeout=900,
                      data=dict(REQUEST="doQuery", LANG="ADQL", QUERY=query, FORMAT="csv",
                                RESPONSEFORMAT="csv", MAXREC=maxrec))
    if r.status_code != 200 or "csv" not in r.headers.get("content-type", ""):
        import re
        msg = re.findall(r"<INFO[^>]*>(.*?)</INFO>", r.text, re.S)
        raise RuntimeError(f"HTTP {r.status_code}: {(msg[0] if msg else r.text[:300]).strip()[:200]}")
    df = pd.read_csv(io.StringIO(r.text))
    if len(df) >= maxrec:
        raise RuntimeError("result truncated at MAXREC - use fewer tiles per request")
    return df


def fetch_tiles(cid, tiles, level, pm0, box, f, label, n_try):
    """One request for these tiles, cached in file f. The server stops a synchronous
    query after ~20 s, and in crowded fields near the disc even a few level-6 tiles take
    longer (it reads every star in them before the motion cut). A request that times
    out is split: each tile into its 16 sub-tiles two levels down, asked for in 8
    smaller requests, and so on down to level 12 if needed."""
    if f.exists():
        return pd.read_csv(f)
    for attempt in range(n_try):
        try:
            t0 = time.time()
            df = run_sync(chunk_query(tiles, pm0, box, level))
            df.to_csv(f, index=False)
            log(f"[{cid}]   request {label}: {len(df):,} stars in {time.time() - t0:.0f}s")
            return df
        except Exception as e:
            if "timed out" in str(e) and level <= 10:
                kids = np.sort(np.concatenate([np.arange(16 * int(t), 16 * int(t) + 16) for t in tiles]))
                groups = np.array_split(kids, min(8, len(kids)))
                log(f"[{cid}]   request {label} timed out: splitting it into {len(groups)} requests at level {level + 2}")
                parts = [fetch_tiles(cid, g, level + 2, pm0, box, f.with_name(f"{f.stem}_{j}.csv"),
                                     f"{label}.{j + 1}", n_try) for j, g in enumerate(groups)]
                df = pd.concat(parts, ignore_index=True)
                df.to_csv(f, index=False)
                return df
            log(f"[{cid}]   request {label} attempt {attempt + 1} failed: {e!r}"[:300])
            time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"{cid}: request {label} failed {n_try} times")


def chunk_query(pixels, pm0, box, level=None):
    fac = 2 ** 35 * 4 ** (12 - (LEVEL if level is None else level))
    ranges, s, e = [], pixels[0], pixels[0]
    for p in pixels[1:]:
        if p == e + 1:
            e = p
        else:
            ranges.append((s, e)); s = e = p
    ranges.append((s, e))
    where = " OR ".join(f"(source_id BETWEEN {a * fac} AND {(b + 1) * fac - 1})" for a, b in ranges)
    return (f"SELECT {COLS} FROM {TABLE} WHERE ({where})"
            f" AND pmra BETWEEN {pm0[0] - box:.4f} AND {pm0[0] + box:.4f}"
            f" AND pmdec BETWEEN {pm0[1] - box:.4f} AND {pm0[1] + box:.4f}"
            f" AND phot_g_mean_mag < {G_LIMIT}")


def ang_dist(ra0, dec0, ra, dec):
    r0, d0, r, d = map(np.radians, (ra0, dec0, ra, dec))
    c = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(r - r0)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def fetch_cluster(row):
    cid = row.id
    out = FIELDS / f"{cid}_field.csv.gz"
    meta = FIELDS / f"{cid}_field.json"
    pm0, box, radius = (row.pmra, row.pmdec), row.pm_box, row.field_radius_deg
    level = int(getattr(row, "level", LEVEL))
    per_query = int(getattr(row, "tiles_per_query", TILES_PER_QUERY))
    plan = dict(ra=row.ra, dec=row.dec, radius_deg=radius, pm0=list(pm0), pm_box=box,
                g_limit=G_LIMIT, level=level, table=TABLE, tap=TAP_URL)
    if out.exists() and meta.exists() and json.loads(meta.read_text()) == plan:
        log(f"[{cid}] already done")
        return cid, "cached"
    # the per-chunk cache is only valid for one exact query plan
    cdir = FIELDS / cid / (f"r{radius:.2f}_box{box}" + ("" if per_query == 12 else f"_t{per_query}")
                           + ("" if level == 6 else f"_L{level}"))
    cdir.mkdir(parents=True, exist_ok=True)
    pix = tile_ranges(row.ra, row.dec, radius, level)
    chunks = [pix[i:i + per_query] for i in range(0, len(pix), per_query)]
    log(f"[{cid}] radius {radius:.2f} deg, PM box +-{box} around ({pm0[0]:.3f},{pm0[1]:.3f}), "
        f"{len(pix)} level-{level} tiles in {len(chunks)} requests")
    parts, missing = [], []
    for k, ch in enumerate(chunks):
        f = cdir / f"chunk_{k:03d}.csv"
        # always the direct (synchronous) query: the server's async job queue
        # jammed on 27 Sep and 20 Oct 2026, while sync requests answered in seconds
        try:
            parts.append(fetch_tiles(cid, ch, level, pm0, box, f, f"{k + 1}/{len(chunks)}",
                                     2 if SKIP_FAILED else 6))
        except RuntimeError:
            if not SKIP_FAILED:
                raise
            missing.extend(int(t) for t in ch)
            log(f"[{cid}]   request {k + 1}: SKIPPED, tiles {list(map(int, ch))} recorded as missing")
    df = pd.concat(parts, ignore_index=True).drop_duplicates("source_id")
    df["r_deg"] = ang_dist(row.ra, row.dec, df["ra"].to_numpy(), df["dec"].to_numpy())
    df = df[df["r_deg"] <= radius].copy()
    df["bp_rp"] = df["phot_bp_mean_mag"] - df["phot_rp_mean_mag"]
    df.to_csv(out, index=False, compression="gzip", float_format="%.7g")
    meta.write_text(json.dumps(plan), encoding="utf-8")
    if missing:          # separate file so the plan comparison above stays exact
        (FIELDS / f"{cid}_missing_tiles.json").write_text(
            json.dumps(dict(level=level, tiles=sorted(missing))), encoding="utf-8")
    elif (FIELDS / f"{cid}_missing_tiles.json").exists():
        # a retry (e.g. --level=8) got every tile: the old missing-tile list no longer applies
        (FIELDS / f"{cid}_missing_tiles.json").unlink()
    log(f"[{cid}] DONE: {len(df):,} stars within {radius:.2f} deg -> {out.name}")
    return cid, len(df)


def check_release_matches_saved_fields():
    """Work-queue Q15 guard. Every committed gaia_fields/<cluster>_field.json records
    the server, table, magnitude limit and tile level the field was downloaded with.
    If the dr3 defaults in this file ever stop matching them, step 2 would silently
    decide all 63 fields are out of date and re-download 525 MB. Run with --check.
    Needs no network."""
    want = dict(table=RELEASES["dr3"]["table"], tap=RELEASES["dr3"]["tap"],
                g_limit=G_LIMIT, level=LEVEL)
    metas = sorted(FIELDS.glob("*_field.json"))
    if not metas:
        print("step2 --check: no saved fields to compare against")
        return 1
    bad = []
    for m in metas:
        got = json.loads(m.read_text(encoding="utf-8"))
        for k, v in want.items():
            if got.get(k) != v:
                bad.append(f"{m.name}: {k} is {got.get(k)!r}, this file now says {v!r}")
    print(f"step2 --check: {len(metas)} saved fields, {len(bad)} disagree with the dr3 defaults")
    for b in bad[:10]:
        print("   ", b)
    if bad:
        print("    -> step 2 would re-download every field. Fix RELEASES['dr3'] or the plan.")
        return 1
    print(f"    release={RELEASE}  table={TABLE}  tap={TAP_URL}  G<{G_LIMIT}  HEALPix level {LEVEL}")
    return 0


def show_query(cluster):
    """Print the ADQL step 2 WOULD send for one cluster's first chunk, without
    contacting any server. This is how to eyeball a new release's query (Q15)."""
    order = targets()
    rows = order[order["id"] == cluster]
    if rows.empty:
        raise SystemExit(f"{cluster} is not in the target list. Try one of: "
                         f"{', '.join(order['id'].head(8))} ...")
    row = next(rows.itertuples())
    pix = tile_ranges(row.ra, row.dec, row.field_radius_deg)
    chunks = [pix[i:i + TILES_PER_QUERY] for i in range(0, len(pix), TILES_PER_QUERY)]
    print(f"# release={RELEASE} ({RELEASES[RELEASE]['note']})")
    print(f"# {cluster}: radius {row.field_radius_deg:.2f} deg -> {len(pix)} tiles "
          f"in {len(chunks)} requests; this is request 1 of {len(chunks)}")
    print(chunk_query(chunks[0], (row.pmra, row.pmdec), row.pm_box))
    return 0


def main():
    if "--check" in sys.argv:
        if ALL:
            raise SystemExit("--check compares the first 63 fields; run it without --all")
        return check_release_matches_saved_fields()
    for a in sys.argv[1:]:
        if a.startswith("--show-query="):
            return show_query(a.split("=", 1)[1])
    FIELDS.mkdir(exist_ok=True)
    order = targets()
    only = set(a for a in sys.argv[1:] if not a.startswith("--"))
    if only:
        order = order[order["id"].isin(only)]
    if "--reverse" in sys.argv:          # a second download process can work from the other end
        order = order.iloc[::-1]
    log(f"=== {len(order)} clusters queued: {', '.join(order['id'])}")
    results = []
    with ThreadPoolExecutor(WORKERS) as ex:
        futs = [ex.submit(fetch_cluster, r) for r in order.itertuples()]
        for fu in futs:
            try:
                results.append(fu.result())
            except Exception:
                log("ERROR " + traceback.format_exc()[-400:])
    log(f"=== finished {len(results)}/{len(order)}")
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)
