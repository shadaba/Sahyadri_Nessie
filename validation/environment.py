"""Redshift-space galaxy overdensity around arbitrary points (group centres or galaxies).

For each centre c and radius R (comoving Mpc/h, redshift space: positions from the observed
redshifts, no peculiar-velocity correction):

    delta_R = N_w(<R) / N_exp(<R) - 1

N_w    weighted count of tracer galaxies within R of c,
N_exp  = integral over the part of the sphere inside the survey of nbar(chi) dV, where nbar(chi)
       is the smoothed mean comoving number density of the (weighted) tracers. The integral is
       a Monte-Carlo average over a fixed set of points in the unit ball, so survey edges (angular
       footprint and redshift limits) and the radial selection are both handled exactly, and
       f_in_R = the fraction of the sphere inside the survey is returned with it.

Tracers (environment.tracer):
  observed   galaxies with their own spectroscopic redshift (OBS = 1), weight 1 / P_SEL
             (all galaxies with weight 1 when the catalogue has no OBS column). Default.
  all        every target at the redshift used by the group finder (z_used: own, borrowed
             or photo-z), weight 1.
  parent     every target at its true redshift-space Z, weight 1: the complete-sample truth,
             mocks only.
An optional absolute-magnitude limit (absmag_max, M - 5 log h) and redshift range (zmin, zmax)
turn the tracer into a volume-limited density-defining population; nbar is always measured
from the tracers themselves, so a flux-limited tracer gives a delta whose mean is zero at every
redshift (but whose shot noise grows with z: see nexp_R).

The footprint is an equal-area (RA, sin Dec) grid of cells (cell_deg) occupied by the targets,
or by a randoms file (environment.randoms, columns RA/DEC) if given; for an RA/Dec box use
environment.box: {ra: [lo, hi], dec: [lo, hi]}.
"""
import numpy as np
from scipy.integrate import quad
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

C_KMS = 299792.458


def comoving(om, zmax=1.5, n=6001):
    """chi(z) in Mpc/h (flat LCDM) and its inverse, as interpolators"""
    E = lambda z: np.sqrt(om * (1 + z) ** 3 + 1 - om)
    zg = np.linspace(0, zmax, n)
    dchi = np.array([quad(lambda x: 1 / E(x), a, b)[0] for a, b in zip(zg[:-1], zg[1:])])
    chi = np.concatenate([[0], np.cumsum(dchi)]) * C_KMS / 100
    return (lambda z: np.interp(z, zg, chi)), (lambda d: np.interp(d, chi, zg))


def to_xyz(ra, dec, d):
    ra, dec = np.radians(ra), np.radians(dec)
    return np.column_stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)]) * d[:, None]


class Footprint:
    """angular mask: equal-area (RA, sin Dec) grid occupied by points, or an RA/Dec box"""

    def __init__(self, ra=None, dec=None, cell_deg=0.2, box=None):
        self.box = box
        if box is None:
            self.nra = int(round(360 / cell_deg))
            self.nsd = int(round(2 / np.radians(cell_deg)))
            self.occ = np.zeros(self.nra * self.nsd, bool)
            self.occ[self.cell(np.asarray(ra), np.asarray(dec))] = True

    def cell(self, ra, dec):
        i = np.clip((np.mod(ra, 360) / 360 * self.nra).astype(np.int64), 0, self.nra - 1)
        j = np.clip(((np.sin(np.radians(dec)) + 1) / 2 * self.nsd).astype(np.int64), 0, self.nsd - 1)
        return j * self.nra + i

    def inside(self, ra, dec):
        if self.box is not None:
            (r0, r1), (d0, d1) = self.box["ra"], self.box["dec"]
            ra = np.mod(ra - r0, 360)
            return (ra < np.mod(r1 - r0, 360) if r1 - r0 < 360 else True) & (dec >= d0) & (dec < d1)
        return self.occ[self.cell(ra, dec)]

    def area_deg2(self):
        if self.box is not None:
            (r0, r1), (d0, d1) = self.box["ra"], self.box["dec"]
            return np.mod(r1 - r0, 360 + 1e-9) * (np.sin(np.radians(d1)) - np.sin(np.radians(d0))) * 180 / np.pi
        return self.occ.sum() * 41252.96 / self.occ.size


def ball_points(k, seed=12345):
    """k fixed quasi-uniform points in the unit ball (stratified in radius)"""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(k, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    r = ((np.arange(k) + rng.uniform(size=k)) / k) ** (1 / 3)
    return v * rng.permutation(r)[:, None]


class Density:
    def __init__(self, ra, dec, z, w, footprint, om, zmin=None, zmax=None, smooth_mpc=30.0,
                 nmc=256, fmin=0.5):
        self.chi_of, self.z_of = comoving(om)
        ok = np.isfinite(z) & np.isfinite(w) & (w > 0)
        zmin = np.nanmin(z[ok]) if zmin is None else zmin
        zmax = np.nanmax(z[ok]) if zmax is None else zmax
        ok &= (z >= zmin) & (z <= zmax)
        self.keep = np.flatnonzero(ok)       # tracer rows used (index into the inputs)
        self.cmin, self.cmax = self.chi_of(zmin), self.chi_of(zmax)
        d = self.chi_of(z[ok])
        self.xyz = to_xyz(ra[ok], dec[ok], d)
        self.w = w[ok].astype(float)
        self.tree = cKDTree(self.xyz)
        self.fp = footprint
        fsky = footprint.area_deg2() / 41252.96
        # nbar(chi): weighted counts per comoving shell volume, Gaussian-smoothed along chi
        self.dc = 2.0
        edges = np.arange(0, self.cmax + 4 * smooth_mpc + self.dc, self.dc)
        cnt = np.histogram(d, edges, weights=self.w)[0]
        vol = fsky * 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
        inr = (edges[:-1] >= self.cmin) & (edges[1:] <= self.cmax)
        # smooth counts and volumes separately (unbiased at the redshift limits)
        sc = gaussian_filter1d(cnt * inr, smooth_mpc / self.dc, mode="constant")
        sv = gaussian_filter1d(vol * inr, smooth_mpc / self.dc, mode="constant")
        self.nbar = np.where(inr, sc / np.maximum(sv, 1e-30), 0.0)
        self.cmid = 0.5 * (edges[1:] + edges[:-1])
        self.P = ball_points(nmc)
        self.fmin = fmin

    def nbar_at(self, chi):
        return np.interp(chi, self.cmid, self.nbar, left=0, right=0)

    def expected(self, c, R, chunk=4000):
        """N_exp and f_in for centres c (n, 3) and radius R"""
        nexp, fin = np.empty(len(c)), np.empty(len(c))
        V = 4 / 3 * np.pi * R ** 3
        for s in range(0, len(c), chunk):
            p = c[s:s + chunk, None, :] + R * self.P[None]         # (m, k, 3)
            d = np.linalg.norm(p, axis=2)
            ra = np.degrees(np.arctan2(p[..., 1], p[..., 0]))
            dec = np.degrees(np.arcsin(np.clip(p[..., 2] / np.maximum(d, 1e-9), -1, 1)))
            ins = self.fp.inside(ra.ravel(), dec.ravel()).reshape(d.shape) & (d >= self.cmin) & (d <= self.cmax)
            fin[s:s + chunk] = ins.mean(1)
            nexp[s:s + chunk] = V * (ins * self.nbar_at(d)).mean(1)
        return nexp, fin

    def counts(self, c, R, own=None, own_c=None, chunk=20000):
        """weighted tracer counts within R; with own (tracer labels) and own_c (centre labels)
        also the weighted count of tracers carrying the centre's own label (to exclude them)"""
        nw, nown = np.zeros(len(c)), np.zeros(len(c))
        for s in range(0, len(c), chunk):
            lists = self.tree.query_ball_point(c[s:s + chunk], R, workers=-1)
            ln = np.fromiter((len(x) for x in lists), np.int64, len(lists))
            if ln.sum() == 0:
                continue
            idx = np.concatenate([np.asarray(x, np.int64) for x in lists])
            ci = np.repeat(np.arange(len(lists)), ln)
            nw[s:s + chunk] = np.bincount(ci, self.w[idx], len(lists))
            if own is not None:
                same = own[idx] == own_c[s:s + chunk][ci]
                nown[s:s + chunk] = np.bincount(ci, self.w[idx] * same, len(lists))
        return nw, nown

    def delta(self, ra, dec, z, radii, own=None, own_c=None):
        """dict of delta_R, delta_ex_R (own label excluded), nexp_R, f_in_R per radius"""
        c = to_xyz(np.asarray(ra, float), np.asarray(dec, float), self.chi_of(np.asarray(z, float)))
        out = {}
        for R in radii:
            tag = f"{R:g}"
            nexp, fin = self.expected(c, R)
            nw, nown = self.counts(c, R, own, own_c)
            bad = (fin < self.fmin) | (nexp <= 0) | ~np.isfinite(z)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"delta_{tag}"] = np.where(bad, np.nan, nw / nexp - 1)
                if own is not None:
                    out[f"delta_ex_{tag}"] = np.where(bad, np.nan, (nw - nown) / nexp - 1)
            out[f"nexp_{tag}"] = np.where(bad, np.nan, nexp)
            out[f"f_in_{tag}"] = fin
        return out


def tracers(gal, mode, pmin=0.05, absmag_max=None):
    """(ra, dec, z, w, row index) of the tracer galaxies; gal has RA, DEC, Z, R_MAG_ABS and
    optionally OBS, P_SEL, z_used"""
    ra, dec = gal["RA"].to_numpy(float), gal["DEC"].to_numpy(float)
    rows = np.arange(len(gal))
    if mode == "observed":
        z = gal["Z"].to_numpy(float)
        if "OBS" in gal:
            obs = gal["OBS"].to_numpy().astype(bool)
            w = np.where(obs, 1 / np.clip(gal["P_SEL"].to_numpy(float), pmin, 1), 0.0)
        else:
            w = np.ones(len(gal))
    elif mode == "all":
        z, w = gal["z_used"].to_numpy(float), np.ones(len(gal))
    elif mode == "parent":
        z, w = gal["Z"].to_numpy(float), np.ones(len(gal))
    else:
        raise ValueError(f"environment.tracer: {mode} (observed, all or parent)")
    if absmag_max is not None:
        w = np.where(gal["R_MAG_ABS"].to_numpy(float) < absmag_max, w, 0.0)
    return ra, dec, z, w, rows
