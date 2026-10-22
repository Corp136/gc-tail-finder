"""
Sky maths without astropy   [CODE]
=================================
Since October 2026 this PC's Smart App Control blocks one of astropy's compiled files
(astropy/time/_parse_times.pyd), which takes astropy.coordinates, astropy.table,
astropy_healpix and pyvo down with it. Everything the pipeline needed from them is
written out here in numpy, following astropy's own definitions so the numbers do not
change:

  icrs_to_galcen / galcen_to_icrs   astropy's Galactocentric frame (v4.0 defaults)
  reflex_corrected_pm               proper motion with the Sun's own motion removed
  gc_direction_pa                   direction of the Galactic Centre on the sky
  ang2pix_nest / cone_tiles         Gaia's HEALPix sky tiles (source_id // 2^35 = level 12)
  orbit_track                       an orbit in the MWPotential2014 Galaxy model (Bovy 2015)

The checks are in check_skymath.py.
"""
import numpy as np
from scipy.special import gamma, gammainc

K = 4.740470463533348          # km/s per (mas/yr * kpc)

# ------------------------------------------------- astropy Galactocentric (v4.0 defaults)
GALCEN_RA, GALCEN_DEC = 266.4051, -28.936175     # Sgr A*
GALCEN_DISTANCE = 8.122                          # kpc
Z_SUN = 0.0208                                   # kpc
V_SUN = np.array([12.9, 245.6, 7.78])            # km/s
ROLL0 = 58.5986320306                            # deg, astropy's _ROLL0


def _rot(angle_deg, axis):
    """astropy.coordinates.matrix_utilities.rotation_matrix (rotates the frame)."""
    a = np.radians(angle_deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, s], [0, -s, c]])
    if axis == "y":
        return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


_R = _rot(ROLL0, "x") @ _rot(-GALCEN_DEC, "y") @ _rot(GALCEN_RA, "z")
_H = _rot(-np.degrees(np.arcsin(Z_SUN / GALCEN_DISTANCE)), "y")
A_GC = _H @ _R                                   # ICRS cartesian -> Galactocentric
OFFSET = -(_H @ np.array([GALCEN_DISTANCE, 0.0, 0.0]))


def _basis(ra, dec):
    ra, dec = np.radians(ra), np.radians(dec)
    r = np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    e_ra = np.array([-np.sin(ra), np.cos(ra), np.zeros_like(ra)])
    e_dec = np.array([-np.sin(dec) * np.cos(ra), -np.sin(dec) * np.sin(ra), np.cos(dec)])
    return r, e_ra, e_dec


def icrs_velocity(ra, dec, d, pmra, pmdec, rv):
    r, e_ra, e_dec = _basis(ra, dec)
    return r * d, r * rv + K * d * (e_ra * pmra + e_dec * pmdec)


def icrs_to_galcen(ra, dec, d, pmra, pmdec, rv):
    """Arrays in, (3, n) position [kpc] and velocity [km/s] out."""
    x, v = icrs_velocity(*(np.atleast_1d(np.asarray(a, float)) for a in (ra, dec, d, pmra, pmdec, rv)))
    return A_GC @ x + OFFSET[:, None], A_GC @ v + V_SUN[:, None]


def galcen_to_icrs(pos, vel):
    """(3, ...) Galactocentric position/velocity -> ra, dec, distance, pmra, pmdec."""
    shp = pos.shape[1:]
    p = A_GC.T @ (pos.reshape(3, -1) - OFFSET[:, None])
    v = A_GC.T @ (vel.reshape(3, -1) - V_SUN[:, None])
    d = np.linalg.norm(p, axis=0)
    ra = np.degrees(np.arctan2(p[1], p[0])) % 360.0
    dec = np.degrees(np.arcsin(np.clip(p[2] / d, -1, 1)))
    _, e_ra, e_dec = _basis(ra, dec)
    pmra = np.sum(v * e_ra, 0) / (K * d)
    pmdec = np.sum(v * e_dec, 0) / (K * d)
    return tuple(a.reshape(shp) for a in (ra, dec, d, pmra, pmdec))


def reflex_corrected_pm(ra, dec, d, pmra, pmdec, rv):
    """The proper motion an observer at the Sun's position but at rest in the Galaxy
    would see (what step 1 used to get from astropy by zeroing galcen_v_sun)."""
    _, v = icrs_velocity(ra, dec, d, pmra, pmdec, rv)
    v = v + A_GC.T @ V_SUN if np.ndim(v) == 1 else v + (A_GC.T @ V_SUN)[:, None]
    _, e_ra, e_dec = _basis(ra, dec)
    return float(np.dot(v, e_ra)) / (K * d), float(np.dot(v, e_dec)) / (K * d)


def gc_direction_pa(ra, dec, d):
    """Position angle (E of N) of the Galactic Centre seen from the cluster."""
    r, e_ra, e_dec = _basis(ra, dec)
    gc = A_GC.T @ (-OFFSET)                      # Galactic Centre in ICRS cartesian
    v = gc - r * d
    return float(np.degrees(np.arctan2(v @ e_ra, v @ e_dec)) % 360.0)


# ------------------------------------------------------------------ HEALPix (nested)
def _spread_bits(v, order):
    out = np.zeros_like(v)
    for b in range(order):
        out |= ((v >> b) & 1) << (2 * b)
    return out


def ang2pix_nest(level, ra, dec):
    """HEALPix nested pixel of (ra, dec), as healpy's ang2pix(nest=True, lonlat=True)."""
    nside = 1 << level
    ra, dec = np.atleast_1d(np.asarray(ra, float)), np.atleast_1d(np.asarray(dec, float))
    z = np.sin(np.radians(dec))
    za = np.abs(z)
    tt = (np.radians(ra) % (2 * np.pi)) * (2 / np.pi)          # in [0, 4)
    ix = np.zeros(len(z), np.int64); iy = np.zeros(len(z), np.int64); face = np.zeros(len(z), np.int64)
    eq = za <= 2.0 / 3.0
    # equatorial belt
    t1 = nside * (0.5 + tt[eq]); t2 = nside * (z[eq] * 0.75)
    jp = (t1 - t2).astype(np.int64); jm = (t1 + t2).astype(np.int64)
    ifp, ifm = jp >> level, jm >> level
    face[eq] = np.where(ifp == ifm, ifp | 4, np.where(ifp < ifm, ifp, ifm + 8))
    ix[eq] = jm & (nside - 1)
    iy[eq] = nside - (jp & (nside - 1)) - 1
    # polar caps
    pc = ~eq
    ntt = np.minimum(3, tt[pc].astype(np.int64))
    tp = tt[pc] - ntt
    tmp = nside * np.sqrt(3 * (1 - za[pc]))
    jp = np.minimum((tp * tmp).astype(np.int64), nside - 1)
    jm = np.minimum(((1.0 - tp) * tmp).astype(np.int64), nside - 1)
    north = z[pc] > 0
    ix[pc] = np.where(north, nside - jm - 1, jp)
    iy[pc] = np.where(north, nside - jp - 1, jm)
    face[pc] = np.where(north, ntt, ntt + 8)
    return (face << (2 * level)) + _spread_bits(ix, level) + (_spread_bits(iy, level) << 1)


def cone_tiles(level, ra0, dec0, radius):
    """Every level-`level` tile that touches the circle. Points are sampled on a grid
    much finer than a tile, out to half a tile beyond the edge, so tiles that only
    clip the circle are kept; step 2 cuts the exact circle afterwards anyway."""
    size = np.degrees(np.sqrt(4 * np.pi / (12 * 4 ** level)))   # tile side, deg
    step = size / 6.0
    rmax = radius + 0.5 * size
    g = np.arange(-rmax, rmax + step, step)
    X, Y = np.meshgrid(g, g)
    keep = np.hypot(X, Y) <= rmax
    ra, dec = inverse_gnomonic(X[keep], Y[keep], ra0, dec0)
    return np.unique(ang2pix_nest(level, ra, dec))


def gnomonic(ra, dec, ra0, dec0):
    """Tangent-plane offsets in degrees (x towards East, y towards North)."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / cosc
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(x), np.degrees(y)


def inverse_gnomonic(x, y, ra0, dec0):
    xr, yr = np.radians(x), np.radians(y)
    rho = np.hypot(xr, yr)
    c = np.arctan(rho)
    d0, a0 = np.radians(dec0), np.radians(ra0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dec = np.arcsin(np.cos(c) * np.sin(d0) + np.where(rho > 0, yr * np.sin(c) * np.cos(d0) / rho, 0))
        ra = a0 + np.arctan2(xr * np.sin(c), rho * np.cos(d0) * np.cos(c) - yr * np.sin(d0) * np.sin(c))
    return np.degrees(ra) % 360.0, np.degrees(dec)


def sep_deg(ra1, dec1, ra2, dec2):
    ra1, dec1, ra2, dec2 = map(np.radians, (ra1, dec1, ra2, dec2))
    c = np.sin(dec1) * np.sin(dec2) + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


# ------------------------------------------------------------ orbit (MWPotential2014)
G = 4.300917270e-6                               # kpc (km/s)^2 / Msun
R0, V0 = 8.0, 220.0                              # galpy's normalisation point


def _m_bulge(r, alpha=1.8, rc=1.9):
    s = 1.5 - alpha / 2
    return 2 * np.pi * rc ** (3 - alpha) * gamma(s) * gammainc(s, (r / rc) ** 2)


def _m_halo(r, a=16.0):
    x = r / a
    return 4 * np.pi * a ** 3 * (np.log1p(x) - x / (1 + x))


def _acc_unit(pos):
    x, y, z = pos
    r = np.sqrt(x * x + y * y + z * z)
    out = []
    for m in (_m_bulge, _m_halo):
        f = -G * m(r) / r ** 3
        out.append(np.array([f * x, f * y, f * z]))
    a, b = 3.0, 0.28
    zb = np.sqrt(z * z + b * b)
    D3 = (x * x + y * y + (a + zb) ** 2) ** 1.5
    disc = np.array([-G * x / D3, -G * y / D3, -G * z * (a + zb) / (zb * D3)])
    return out[0], disc, out[1]


_units = _acc_unit(np.array([[R0], [0.0], [0.0]]))
# galpy's "normalize": bulge, disc and halo give 5%, 60% and 35% of v0^2/R0 at R0
_AMP = [f * V0 ** 2 / R0 / -u_[0, 0] for f, u_ in zip((0.05, 0.6, 0.35), _units)]


def acc(pos):
    return sum(amp * u_ for amp, u_ in zip(_AMP, _acc_unit(pos)))


def integrate(p0, v0, t_myr, dt_myr=0.25):
    """Leapfrog from (3, k) start points; returns positions/velocities (n, 3, k)."""
    tu = 977.792221                                # Myr per kpc/(km/s)
    n = int(abs(t_myr) / dt_myr)
    h = np.sign(t_myr) * dt_myr / tu
    p, v = p0.copy(), v0.copy()
    P, V = np.empty((n, 3, p.shape[1])), np.empty((n, 3, p.shape[1]))
    a = acc(p)
    for i in range(n):
        v = v + 0.5 * h * a
        p = p + h * v
        a = acc(p)
        v = v + 0.5 * h * a
        P[i], V[i] = p, v
    return P, V


def orbit_track(ra, dec, d, pmra, pmdec, rv, radius, t_myr=600.0, dt_myr=0.25):
    """The cluster's orbit on the sky, ahead and behind, up to where it first leaves a
    circle of `radius` degrees (later passes through the field are not its tail).
    Returns a dict of arrays: ra, dec, d, pmra, pmdec, and side (+1 ahead, -1 behind),
    starting at the cluster itself."""
    p0, v0 = icrs_to_galcen(ra, dec, d, pmra, pmdec, 0.0 if not np.isfinite(rv) else rv)
    parts = {k: [np.atleast_1d(v)] for k, v in dict(ra=ra, dec=dec, d=d, pmra=pmra, pmdec=pmdec, side=0).items()}
    for sign in (+1, -1):
        P, V = integrate(p0, v0, sign * t_myr, dt_myr)
        a, b, dd, pa, pb = galcen_to_icrs(P[:, :, 0].T, V[:, :, 0].T)
        s = sep_deg(ra, dec, a, b)
        out = np.nonzero(s > radius)[0]
        k = out[0] + 1 if len(out) else len(s)
        for key, val in zip(("ra", "dec", "d", "pmra", "pmdec"), (a, b, dd, pa, pb)):
            parts[key].append(val[:k])
        parts["side"].append(np.full(k, sign))
    return {k: np.concatenate(v) for k, v in parts.items()}
