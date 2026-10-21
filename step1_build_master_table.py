"""
STEP 1 - Build one master table of ALL Milky Way globular clusters   [CODE]
=====================================================================
Plain idea: before looking for tails, collect everything the catalogs
already know about each cluster - where it is, how far, how it moves, how
big its "tidal boundary" is, how much mass it has already lost, and whether
it rotates. Then work out, for each cluster, which way its tails SHOULD
point and how big a patch of sky to search.

Inputs (downloaded once, stored in catalogs/):
  baumgardt_orbits_table.txt    Baumgardt GC database, orbits (164 GCs)
      https://people.smp.uq.edu.au/HolgerBaumgardt/globular/orbits_table.txt
  baumgardt_combined_table.txt  Baumgardt GC database, structure/mass (165)
      https://people.smp.uq.edu.au/HolgerBaumgardt/globular/combined_table.txt
  harris2010_mwgc.dat           Harris (1996, 2010 edition): [Fe/H], E(B-V)
      https://physics.mcmaster.ca/~harris/mwgc.dat
  ../data/vsigma_summary.json   OUR V/sigma results (24 clusters)

Output: catalogs/master_clusters.csv  (one row per cluster)

Derived columns (all explained in README.md):
  r_t_deg          tidal radius on the sky (deg)
  filling          r_h,m / r_t   ("how full the cluster's Roche lobe is")
  mass_lost_frac   1 - M_now / M_initial  (Baumgardt & Makino 2003 model)
  ecc              orbital eccentricity (R_apo-R_peri)/(R_apo+R_peri)
  pm_reflex_*      proper motion with the Sun's own motion removed -> the
                   direction the cluster REALLY travels along its orbit.
                   Tidal tails line up with this, not with the raw PM.
  pa_orbit_deg     position angle (E of N) of that true motion on the sky
  pa_gc_deg        position angle of the direction toward the Galactic
                   Centre (tails near the cluster bend toward/away from it)
  field_radius_deg / pm_box   the Gaia query plan for STEP 2
  feasibility      rough "can Gaia see a tail here?" flag
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import astropy.units as u
from astropy.coordinates import (SkyCoord, Galactocentric, ICRS,
                                 CartesianDifferential, CartesianRepresentation)

HERE = Path(__file__).parent
CAT = HERE / "catalogs"
APPDATA = HERE.parent / "data" if (HERE.parent / "data" / "vsigma_summary.json").exists() else HERE / "data"

OWN24 = ["NGC104", "NGC1851", "NGC2419", "NGC288", "NGC362", "NGC5024",
         "NGC5139", "NGC5272", "NGC5286", "NGC5904", "NGC6121", "NGC6266",
         "NGC6273", "NGC6341", "NGC6397", "NGC6440", "NGC6544", "NGC6656",
         "NGC6752", "NGC6809", "NGC7078", "NGC7089", "Pal5", "Terzan5"]

# Clusters with well-established, Gaia-visible tails: the "does our method
# work?" check (validated against the literature review, see README).
CALIBRATORS = ["NGC5466", "NGC3201", "NGC4590", "Pal5", "NGC5904", "NGC6341",
               "NGC1261", "NGC7099", "NGC2298", "NGC6362", "NGC7492", "NGC5053"]

ORB_COLS = ["name", "ra", "dec", "l", "b", "R_sun", "dR_sun", "R_gc", "rv", "rv_err",
            "pmra", "pmra_err", "pmdec", "pmdec_err", "pm_corr", "X", "dX", "Y", "dY",
            "Z", "dZ", "U", "dU", "V", "dV", "W", "dW", "R_peri", "dR_peri", "R_apo", "dR_apo"]
COMB_COLS = ["name", "ra_c", "dec_c", "R_sun_c", "dR_sun_c", "R_gc_c", "dR_gc_c", "N_RV", "N_PM",
             "mass", "dmass", "Vmag", "dVmag", "ML_V", "dML_V", "r_c_pc", "r_hl_pc", "r_hm_pc",
             "r_t_pc", "lg_rho_c", "lg_rho_hm", "lg_sig_c", "lg_sig_hm", "lg_trh_yr",
             "lg_Mini", "T_diss_gyr", "MF_mlow", "MF_mhigh", "MF_slope", "dMF_slope",
             "sig0", "v_esc", "eta_c", "eta_h", "A_rot", "dA_rot", "P_rot"]


def norm(name):
    """'NGC_104' / 'NGC 104' -> 'NGC104'; 'Pal_5' -> 'Pal5'."""
    return re.sub(r"[\s_]+", "", str(name))


def read_ws(path, cols):
    rows = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        tok = line.split()
        tok = tok + [None] * (len(cols) - len(tok))       # rotation cols missing for many
        rows.append(dict(zip(cols, tok[:len(cols)])))
    df = pd.DataFrame(rows)
    for c in cols[1:]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["id"] = df["name"].map(norm)
    return df


def read_harris(path):
    """Part II of mwgc.dat: [Fe/H], E(B-V). Fixed-width, first 12 chars = ID."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    start = next(i for i, l in enumerate(lines) if "[Fe/H]" in l and "E(B-V)" in l)
    out = {}
    for l in lines[start + 1:]:
        if "v_r" in l or "c " in l[:15] and "r_c" in l:
            break
        if not l.strip():
            if out:
                break
            continue
        name = norm(l[:12].strip())
        m = re.match(r"\s*(-?\d+\.\d+)?\s+(\d+)?\s+(\d+\.\d+)?", l[12:30])
        feh = float(m.group(1)) if m and m.group(1) else np.nan
        ebv = float(m.group(3)) if m and m.group(3) else np.nan
        out[name] = (feh, ebv)
    return out


def pa_of(dx_east, dy_north):
    """Position angle East of North, degrees in [0, 360)."""
    return float(np.degrees(np.arctan2(dx_east, dy_north)) % 360.0)


def reflex_corrected(row):
    """Remove the Sun's motion: what PM would an observer at the Sun's
    position but AT REST relative to the Galaxy see? That is the direction
    the cluster moves along its orbit (gala's reflex_correct, done by hand)."""
    c = SkyCoord(ra=row.ra * u.deg, dec=row.dec * u.deg, distance=row.R_sun * u.kpc,
                 pm_ra_cosdec=row.pmra * u.mas / u.yr, pm_dec=row.pmdec * u.mas / u.yr,
                 radial_velocity=row.rv * u.km / u.s, frame="icrs")
    gc_frame = Galactocentric()                               # astropy v4.0 defaults
    g = c.transform_to(gc_frame)
    rest = Galactocentric(galcen_distance=gc_frame.galcen_distance, z_sun=gc_frame.z_sun,
                          roll=gc_frame.roll,
                          galcen_v_sun=CartesianDifferential([0, 0, 0] * u.km / u.s))
    rep = g.data.without_differentials()
    dif = g.data.differentials["s"]
    g0 = SkyCoord(rep.with_differentials(dif), frame=rest)
    back = g0.transform_to(ICRS())
    return float(back.pm_ra_cosdec.to_value(u.mas / u.yr)), float(back.pm_dec.to_value(u.mas / u.yr))


def gc_direction_pa(row):
    """PA of the Galactic Centre as seen from the cluster, projected on the sky."""
    c = SkyCoord(ra=row.ra * u.deg, dec=row.dec * u.deg, distance=row.R_sun * u.kpc)
    gcen = SkyCoord(Galactocentric(x=0 * u.kpc, y=0 * u.kpc, z=0 * u.kpc)).transform_to(ICRS())
    # unit vectors in the tangent plane at the cluster
    ra, dec = np.radians(row.ra), np.radians(row.dec)
    e_east = np.array([-np.sin(ra), np.cos(ra), 0.0])
    e_north = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    v = (gcen.cartesian.xyz - c.cartesian.xyz).to_value(u.kpc)
    return pa_of(v @ e_east, v @ e_north)


def query_plan(row):
    """How big a patch of sky to ask Gaia for, and how wide a PM box.
    Crowded low-latitude fields get smaller circles so each download stays
    manageable; nearby clusters get a wider PM box because their tail stars
    drift more in PM along the tail."""
    ab = abs(row.b)
    if ab >= 40:
        rmax = 5.0
    elif ab >= 20:
        rmax = 4.0
    elif ab >= 10:
        rmax = 3.0
    else:
        rmax = 2.0
    # Always use the largest circle the field density allows: tails reach
    # many degrees (Pal 5: >20 deg) whatever the cluster's own size is.
    r = rmax
    box = 2.5 if row.R_sun < 5 else 2.0
    return r, box


def feasibility(row):
    ab, ebv = abs(row.b), row.ebv
    bulge = (abs(((row.l + 180) % 360) - 180) < 30) and ab < 15
    if ab < 5 or (np.isfinite(ebv) and ebv > 1.0):
        return "not feasible (Galactic plane / heavy dust)"
    if bulge or ab < 10 or (np.isfinite(ebv) and ebv > 0.5):
        return "hard (crowded/reddened field)"
    if row.R_sun > 40:
        return "hard (too distant: few stars above Gaia limit)"
    return "good"


def main():
    orb = read_ws(CAT / "baumgardt_orbits_table.txt", ORB_COLS)
    comb = read_ws(CAT / "baumgardt_combined_table.txt", COMB_COLS)
    df = orb.merge(comb.drop(columns=["name"]), on="id", how="outer")
    harris = read_harris(CAT / "harris2010_mwgc.dat")
    df["feh"] = df["id"].map(lambda k: harris.get(k, (np.nan, np.nan))[0])
    df["ebv"] = df["id"].map(lambda k: harris.get(k, (np.nan, np.nan))[1])

    # StarStream (Chen, Gnedin & Price-Whelan 2025, arXiv:2510.14924): an
    # independent automated Gaia DR3 stream search around 128 GCs, with
    # MEASURED mass-loss rates for the 34 high-quality streams.
    # https://github.com/ybillchen/StarStream_DR
    hq = pd.read_csv(CAT / "starstream_gc_high_quality.txt", sep=r"\s+", comment="#", header=None,
                     names=["name", "l_ss", "b_ss", "dsun_ss", "Av_ss", "Nbg_ss", "Ndetect_ss", "Mgc_1e5",
                            "Otid_ss", "rh_ss", "Mdot", "Mdot_up", "Mdot_lo"])
    lq = pd.read_csv(CAT / "starstream_gc_low_quality.txt", sep=r"\s+", comment="#", header=None,
                     names=["name", "l_ss", "b_ss", "dsun_ss", "Av_ss", "Nbg_ss", "Ndetect_ss"])
    hq["id"] = hq["name"].map(norm); lq["id"] = lq["name"].map(norm)
    df["starstream"] = np.where(df["id"].isin(hq["id"]), "high quality",
                                np.where(df["id"].isin(lq["id"]), "low quality", "no stream"))
    df = df.merge(hq[["id", "Mdot", "Mdot_up", "Mdot_lo", "Mgc_1e5"]], on="id", how="left")
    # fraction of the cluster's CURRENT mass lost per Gyr (Mdot in Msun/Myr)
    df["mdot_frac_per_gyr"] = df["Mdot"] * 1000.0 / (df["Mgc_1e5"] * 1e5)

    df = df[df["ra"].notna() & df["R_sun"].notna()].copy()
    df["r_t_deg"] = np.degrees(df["r_t_pc"] / (df["R_sun"] * 1000.0))
    df["r_hl_deg"] = np.degrees(df["r_hl_pc"] / (df["R_sun"] * 1000.0))
    df["filling"] = df["r_hm_pc"] / df["r_t_pc"]
    df["M_ini"] = 10 ** df["lg_Mini"]
    df["mass_lost_frac"] = 1.0 - df["mass"] / df["M_ini"]
    df["ecc"] = (df["R_apo"] - df["R_peri"]) / (df["R_apo"] + df["R_peri"])
    df["trh_gyr"] = 10 ** df["lg_trh_yr"] / 1e9

    pmx, pmy, pa_orb, pa_gc, pa_pm = [], [], [], [], []
    for row in df.itertuples():
        try:
            a, d = reflex_corrected(row)
        except Exception:
            a, d = np.nan, np.nan
        pmx.append(a); pmy.append(d)
        pa_orb.append(pa_of(a, d) if np.isfinite(a) else np.nan)
        pa_pm.append(pa_of(row.pmra, row.pmdec))
        try:
            pa_gc.append(gc_direction_pa(row))
        except Exception:
            pa_gc.append(np.nan)
    df["pm_reflex_ra"], df["pm_reflex_dec"] = pmx, pmy
    df["pa_orbit_deg"], df["pa_pm_helio_deg"], df["pa_gc_deg"] = pa_orb, pa_pm, pa_gc

    plan = [query_plan(r) for r in df.itertuples()]
    df["field_radius_deg"] = [p[0] for p in plan]
    # Second pass: the nearest clusters have tidal radii of 1-2 deg, so the
    # latitude-based circle reached only 2-3 r_t. catalogs/field_overrides.json
    # widens them to ~4 r_t (sized from the first download's star density).
    ov_path = CAT / "field_overrides.json"
    if ov_path.exists():
        ov = json.loads(ov_path.read_text(encoding="utf-8"))
        df["field_radius_deg"] = [ov.get(i, r) for i, r in zip(df["id"], df["field_radius_deg"])]
    # Third pass (full census, 2026-10-20): the 102 clusters outside the first 63 fields.
    # In crowded or dusty fields the radius is min(rule, max(1 deg, 8 r_t)); the rule is
    # written in the file's "_rule" entry. The first 63 plans are not touched.
    ov2_path = CAT / "field_overrides_census2.json"
    if ov2_path.exists():
        ov2 = json.loads(ov2_path.read_text(encoding="utf-8"))
        df["field_radius_deg"] = [ov2.get(i, r) for i, r in zip(df["id"], df["field_radius_deg"])]
    df["pm_box"] = [p[1] for p in plan]
    df["feasibility"] = [feasibility(r) for r in df.itertuples()]
    df["own24"] = df["id"].isin(OWN24)
    df["calibrator"] = df["id"].isin(CALIBRATORS)

    # our own V/sigma results
    vs = json.loads((APPDATA / "vsigma_summary.json").read_text(encoding="utf-8"))
    rows = vs["clusters"] if isinstance(vs, dict) and "clusters" in vs else vs
    if isinstance(rows, dict):
        rows = list(rows.values())
    vmap = {norm(r["cluster"]): r for r in rows if isinstance(r, dict) and "cluster" in r}
    for k in ["vsig_peak", "vsig_peak_err", "quality", "rotation_detected", "dyn_age", "age_gyr"]:
        df["our_" + k] = df["id"].map(lambda i: vmap.get(i, {}).get(k))

    missing = [c for c in OWN24 if c not in set(df["id"])]
    if missing:
        print("WARNING: own clusters missing from Baumgardt tables:", missing)
    df = df.sort_values(["own24", "calibrator", "R_sun"], ascending=[False, False, True])
    keep = ["id", "ra", "dec", "l", "b", "R_sun", "R_gc", "rv", "pmra", "pmdec",
            "pm_reflex_ra", "pm_reflex_dec", "pa_orbit_deg", "pa_pm_helio_deg", "pa_gc_deg",
            "R_peri", "R_apo", "ecc", "mass", "M_ini", "mass_lost_frac", "T_diss_gyr",
            "MF_slope", "dMF_slope", "r_c_pc", "r_hl_pc", "r_hm_pc", "r_t_pc", "r_t_deg",
            "r_hl_deg", "filling", "trh_gyr", "sig0", "A_rot", "dA_rot", "P_rot", "feh", "ebv",
            "field_radius_deg", "pm_box", "feasibility", "own24", "calibrator",
            "starstream", "Mdot", "Mdot_up", "Mdot_lo", "mdot_frac_per_gyr",
            "our_vsig_peak", "our_vsig_peak_err", "our_quality", "our_rotation_detected",
            "our_dyn_age", "our_age_gyr"]
    df[keep].to_csv(CAT / "master_clusters.csv", index=False, float_format="%.5g")
    print(f"{len(df)} clusters -> catalogs/master_clusters.csv")
    show = df[df["own24"] | df["calibrator"]][["id", "b", "R_sun", "r_t_deg", "filling",
                                                "mass_lost_frac", "pa_orbit_deg", "pa_pm_helio_deg",
                                                "field_radius_deg", "feasibility"]]
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
    main()
