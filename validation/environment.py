"""Galaxy overdensity in redshift space around arbitrary points (group centres or galaxies).

For each centre c and aperture of radius R (comoving Mpc/h):

    delta_R = N_w(aperture) / N_exp(aperture) - 1

Aperture (environment.shape):
  cylinder  (default) projected radius R, half-length along the centre's line of sight
            L = los_kms (1 + z) / H(z) (+-1000 km/s ~ +-10 Mpc/h): long enough to contain the
            fingers of god, so the count does not depend on the redshift-space distortions of
            the group itself.
  sphere    radius R in redshift-space comoving coordinates.
N_w    weighted count of tracer galaxies in the aperture,
N_exp  integral over the part of the aperture inside the survey of nbar(chi) dV; nbar(chi) is the
       smoothed mean comoving density of the (weighted) tracers. The integral is a Monte-Carlo
       average over a fixed set of points in the unit aperture, so survey edges (footprint and
       redshift limits) and the radial selection are handled exactly; f_in_R = the fraction of
       the aperture inside the survey.

Tracers (environment.tracer):
  observed   galaxies with their own spectroscopic redshift (OBS = 1), weight 1 / P_SEL
             (all galaxies with weight 1 without an OBS column). Default.
  all        every target at the redshift used by the group finder (z_used), weight 1.
  parent     every target at its true redshift-space Z, weight 1 (mocks: complete-sample truth).
absmag_max (M - 5 log h) with zmin/zmax gives a volume-limited density-defining population.

Corrections for the redshift dependence of a flux-limited tracer (whose galaxies are brighter,
hence more biased, at higher z):
  percentile  pct_R: percentile (0-100) of delta_ex_R among the tracer galaxies at the same
              redshift (each with its own group excluded, as delta_ex of a group), weighted
              1/P_SEL. Same-population ranking: insensitive to the bias and noise drifts.
  bias        delta_bc_R = delta_R * b(z_ref) / b(z). b(z) is measured from the data against a
              volume-limited reference (the tracers brighter than the faint limit at the top of
              the redshift range, or bias_ref_absmag) at the same random points, so that cosmic
              variance cancels: b(z)/b_ref = [Var(d) - shot] / [Cov(d, d_ref) - cross shot],
              then a monotonic (non-decreasing, isotonic) fit in z.
  volume-limited  delta_vl_R, delta_ex_vl_R (and nexp_vl_R) from that reference alone: the same
              galaxy population at every redshift (fewer tracers, more shot noise). Valid where clustering is near-linear (R ~ 10).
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

    def sample(self, n, rng):
        """n uniform random directions inside the footprint"""
        if self.box is not None:
            (r0, r1), (d0, d1) = self.box["ra"], self.box["dec"]
            ra = np.mod(r0 + rng.uniform(0, np.mod(r1 - r0, 360 + 1e-9), n), 360)
            sd = rng.uniform(np.sin(np.radians(d0)), np.sin(np.radians(d1)), n)
        else:     # equal-area cells: pick occupied cells uniformly, then uniform inside the cell
            c = rng.choice(np.flatnonzero(self.occ), n)
            i, j = c % self.nra, c // self.nra
            ra = (i + rng.uniform(size=n)) * 360 / self.nra
            sd = (j + rng.uniform(size=n)) * 2 / self.nsd - 1
        return ra, np.degrees(np.arcsin(np.clip(sd, -1, 1)))


def unit_points(k, shape, seed=12345):
    """k fixed quasi-uniform points in the unit ball (sphere) or the unit cylinder
    (columns: x, y in the unit disk, t in [-1, 1] along the axis)"""
    rng = np.random.default_rng(seed)
    if shape == "sphere":
        v = rng.normal(size=(k, 3))
        v /= np.linalg.norm(v, axis=1)[:, None]
        r = ((np.arange(k) + rng.uniform(size=k)) / k) ** (1 / 3)
        return v * rng.permutation(r)[:, None]
    r = np.sqrt((np.arange(k) + rng.uniform(size=k)) / k)
    phi = rng.uniform(0, 2 * np.pi, k)
    t = rng.permutation((np.arange(k) + rng.uniform(size=k)) / k * 2 - 1)
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), t])


def los_basis(c):
    """unit line of sight u and two perpendicular unit vectors for centres c (n, 3)"""
    u = c / np.linalg.norm(c, axis=1)[:, None]
    ref = np.where(np.abs(u[:, 2:3]) < 0.9, [[0, 0, 1.0]], [[1.0, 0, 0]])
    e1 = np.cross(u, ref)
    e1 /= np.linalg.norm(e1, axis=1)[:, None]
    return u, e1, np.cross(u, e1)


class Density:
    def __init__(self, ra, dec, z, w, footprint, om, zmin=None, zmax=None, smooth_mpc=30.0,
                 nmc=256, fmin=0.5, shape="cylinder", los_kms=1000.0):
        self.om = om
        self.chi_of, self.z_of = comoving(om)
        self.shape, self.los_kms = shape, los_kms
        ok = np.isfinite(z) & np.isfinite(w) & (w > 0)
        zmin = np.nanmin(z[ok]) if zmin is None else zmin
        zmax = np.nanmax(z[ok]) if zmax is None else zmax
        ok &= (z >= zmin) & (z <= zmax)
        self.keep = np.flatnonzero(ok)       # tracer rows used (index into the inputs)
        self.zmin, self.zmax = zmin, zmax
        self.cmin, self.cmax = self.chi_of(zmin), self.chi_of(zmax)
        d = self.chi_of(z[ok])
        self.ztr = z[ok]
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
        self.P = unit_points(nmc, shape)
        self.fmin = fmin
        self.monotonic = True      # bias fit: non-decreasing with z ("auto" would also allow decreasing)

    def nbar_at(self, chi):
        return np.interp(chi, self.cmid, self.nbar, left=0, right=0)

    def half_length(self, z):
        """cylinder half-length (comoving Mpc/h) for +-los_kms at redshift z"""
        E = np.sqrt(self.om * (1 + z) ** 3 + 1 - self.om)
        return self.los_kms * (1 + z) / (100 * E)

    def expected(self, c, R, L, chunk=4000):
        """N_exp and f_in for centres c (n, 3), radius R and half-lengths L (n,)"""
        nexp, fin = np.empty(len(c)), np.empty(len(c))
        for s in range(0, len(c), chunk):
            cc = c[s:s + chunk]
            if self.shape == "sphere":
                p = cc[:, None, :] + R * self.P[None]                  # (m, k, 3)
                V = np.full(len(cc), 4 / 3 * np.pi * R ** 3)
            else:
                u, e1, e2 = los_basis(cc)
                ls = L[s:s + chunk, None, None]
                p = (cc[:, None, :] + R * (self.P[None, :, 0:1] * e1[:, None] + self.P[None, :, 1:2] * e2[:, None])
                     + ls * self.P[None, :, 2:3] * u[:, None])
                V = 2 * np.pi * R ** 2 * L[s:s + chunk]
            d = np.linalg.norm(p, axis=2)
            ra = np.degrees(np.arctan2(p[..., 1], p[..., 0]))
            dec = np.degrees(np.arcsin(np.clip(p[..., 2] / np.maximum(d, 1e-9), -1, 1)))
            ins = self.fp.inside(ra.ravel(), dec.ravel()).reshape(d.shape) & (d >= self.cmin) & (d <= self.cmax)
            fin[s:s + chunk] = ins.mean(1)
            nexp[s:s + chunk] = V * (ins * self.nbar_at(d)).mean(1)
        return nexp, fin

    def counts(self, c, R, L, own=None, own_c=None, max_pairs=3e7):
        """weighted tracer counts in the aperture: sum w, sum w^2, and (with own: tracer labels,
        own_c: centre labels) the weighted count of tracers carrying the centre's own label"""
        n = len(c)
        nw, nw2, nown = np.zeros(n), np.zeros(n), np.zeros(n)
        rq = np.full(n, float(R)) if self.shape == "sphere" else np.sqrt(R ** 2 + L ** 2)
        u = c / np.linalg.norm(c, axis=1)[:, None]
        # chunk size from the expected number of pairs
        mean_n = max(len(self.w) / max(4 / 3 * np.pi * (self.cmax ** 3 - self.cmin ** 3) *
                                       self.fp.area_deg2() / 41252.96, 1e-9), 1e-9)
        per = 20 * mean_n * 4 / 3 * np.pi * np.max(rq) ** 3 + 10
        chunk = int(np.clip(max_pairs / per, 500, 50000))
        for s in range(0, n, chunk):
            sl = slice(s, s + chunk)
            lists = self.tree.query_ball_point(c[sl], rq[sl], workers=-1)
            ln = np.fromiter((len(x) for x in lists), np.int64, len(lists))
            if ln.sum() == 0:
                continue
            idx = np.concatenate([np.asarray(x, np.int64) for x in lists])
            ci = np.repeat(np.arange(len(lists)), ln)
            w = self.w[idx]
            if self.shape != "sphere":
                dv = self.xyz[idx] - c[sl][ci]
                sp = np.einsum("ij,ij->i", dv, u[sl][ci])
                perp2 = np.einsum("ij,ij->i", dv, dv) - sp ** 2
                w = w * ((np.abs(sp) <= L[sl][ci]) & (perp2 <= R ** 2))
            nw[sl] = np.bincount(ci, w, len(lists))
            nw2[sl] = np.bincount(ci, w * self.w[idx], len(lists))
            if own is not None:
                nown[sl] = np.bincount(ci, w * (own[idx] == own_c[sl][ci]), len(lists))
        return nw, nw2, nown

    def delta(self, ra, dec, z, radii, own=None, own_c=None, extra=False):
        """dict of delta_R, delta_ex_R (own label excluded), nexp_R, f_in_R per radius
        (with extra also the shot-noise variance var_shot_R)"""
        z = np.asarray(z, float)
        zc = np.where(np.isfinite(z), z, 0)
        c = to_xyz(np.asarray(ra, float), np.asarray(dec, float), self.chi_of(zc))
        L = self.half_length(zc)
        out = {}
        for R in radii:
            tag = f"{R:g}"
            nexp, fin = self.expected(c, R, L)
            nw, nw2, nown = self.counts(c, R, L, own, own_c)
            bad = (fin < self.fmin) | (nexp <= 0) | ~np.isfinite(z)
            with np.errstate(divide="ignore", invalid="ignore"):
                out[f"delta_{tag}"] = np.where(bad, np.nan, nw / nexp - 1)
                if own is not None:
                    out[f"delta_ex_{tag}"] = np.where(bad, np.nan, (nw - nown) / nexp - 1)
                if extra:
                    out[f"var_shot_{tag}"] = np.where(bad, np.nan, nw2 / nexp ** 2)
            out[f"nexp_{tag}"] = np.where(bad, np.nan, nexp)
            out[f"f_in_{tag}"] = fin
        return out

    def random_points(self, n, seed=7):
        """n points inside the survey, uniform in comoving distance (so that every redshift bin
        is populated) and uniform on the footprint"""
        rng = np.random.default_rng(seed)
        ra, dec = self.fp.sample(n, rng)
        return ra, dec, self.z_of(rng.uniform(self.cmin, self.cmax, n))

    def bias_curve(self, R, zref, ref, nrand=100000, nbins=12, seed=7):
        """relative bias b(z)/b(zref) of these tracers, measured against a volume-limited reference
        tracer `ref` (a Density of a subset of the same galaxies, with the same weights) at the
        same random points, so that cosmic variance cancels:
            A(z) = [Var(d) - <shot>] / [Cov(d, d_ref) - <cross shot>]  ~  b(z) / b_ref
        (the reference galaxies are also tracers: cross shot = sum w^2 over them / (nexp nexp_ref)).
        Returns (b_rel function, table)."""
        ra, dec, z = self.random_points(nrand, seed)
        d = self.delta(ra, dec, z, [R], extra=True)
        r = ref.delta(ra, dec, z, [R], extra=True)
        t = f"{R:g}"
        dF, sF, nF = d[f"delta_{t}"], d[f"var_shot_{t}"], d[f"nexp_{t}"]
        dR, sR, nR = r[f"delta_{t}"], r[f"var_shot_{t}"], r[f"nexp_{t}"]
        ok = np.isfinite(dF) & np.isfinite(dR)
        z, dF, sF, dR, cross = z[ok], dF[ok], sF[ok], dR[ok], (sR * nR / nF)[ok]
        edges = self.z_of(np.linspace(self.cmin, self.cmax, nbins + 1))
        zb, amp, err = [], [], []
        Vap = 2 * np.pi * R ** 2 * self.half_length(np.median(z)) if self.shape != "sphere" else 4 / 3 * np.pi * R ** 3
        fsky = self.fp.area_deg2() / 41252.96
        for a, b in zip(edges[:-1], edges[1:]):
            m = np.flatnonzero((z >= a) & (z < b))
            vshell = fsky * 4 / 3 * np.pi * (self.chi_of(b) ** 3 - self.chi_of(a) ** 3)
            if len(m) < 300 or vshell < 20 * Vap:          # too few independent apertures
                continue
            est = lambda q: (np.var(dF[q]) - np.mean(sF[q])) / (np.cov(dF[q], dR[q])[0, 1] - np.mean(cross[q]))
            A = est(m)
            # error from 8 sub-samples of the points (block jackknife in RA order)
            blocks = np.array_split(m[np.argsort(ra[ok][m])], 8)
            jk = np.array([est(np.concatenate(blocks[:k] + blocks[k + 1:])) for k in range(8)])
            e = np.sqrt(7 / 8 * np.sum((jk - jk.mean()) ** 2))
            if not (np.isfinite(A) and A > 0 and np.isfinite(e)):
                continue
            zb.append(0.5 * (a + b)); amp.append(A); err.append(max(e, 1e-3))
        zb, amp, err = map(np.array, (zb, amp, err))
        if len(zb) < 3:
            return (lambda zz: np.ones_like(np.asarray(zz, float))), {}
        # a flux-limited tracer gets brighter, hence more biased, with z: monotonic (isotonic) fit,
        # weighted 1/err^2, interpolated linearly and held constant outside the measured range
        from sklearn.isotonic import IsotonicRegression
        fit = IsotonicRegression(increasing=self.monotonic).fit(zb, amp, sample_weight=1 / err ** 2).predict(zb)
        bfun = lambda zz: np.interp(np.asarray(zz, float), zb, fit)
        bref = bfun(zref)
        table = {"R": R, "z_ref": zref, "z": zb.round(4).tolist(),
                 "b_rel_measured": (amp / bref).round(4).tolist(), "b_rel_err": (err / bref).round(4).tolist(),
                 "b_rel_fit": (fit / bref).round(4).tolist(), "z_range": [float(zb.min()), float(zb.max())]}
        return (lambda zz: bfun(zz) / bref), table


def tracers(gal, mode, pmin=0.05, absmag_max=None):
    """(ra, dec, z, w) of the tracer candidates (one per row of gal); gal has RA, DEC, Z,
    R_MAG_ABS and optionally OBS, P_SEL, z_used"""
    ra, dec = gal["RA"].to_numpy(float), gal["DEC"].to_numpy(float)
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
    return ra, dec, z, w


def footprint_from(e, gal):
    import pandas as pd
    if e.get("box"):
        return Footprint(box=e["box"])
    if e.get("randoms"):
        f = e["randoms"]
        r = pd.read_parquet(f, columns=["RA", "DEC"]) if f.endswith(".parquet") else pd.read_csv(f, usecols=["RA", "DEC"])
        return Footprint(r.RA.values, r.DEC.values, e["cell_deg"])
    return Footprint(gal["RA"].to_numpy(float), gal["DEC"].to_numpy(float), e["cell_deg"])


def measure(gal, label, centres, e, om, verbose=True):
    """environment columns for centres = (ra, dec, z, own label) given the galaxies (gal rows with
    RA, DEC, Z, R_MAG_ABS, OBS, P_SEL, z_used) and label: the group of every row, with a unique
    negative label for rows in no group. Returns (columns, info)."""
    radii = [float(r) for r in (e.get("radii") or [])]
    if not radii:
        return {}, {}
    ra, dec, z, w = tracers(gal, e["tracer"], absmag_max=e.get("absmag_max"))
    fp = footprint_from(e, gal)
    D = Density(ra, dec, z, w, fp, om, e.get("zmin"), e.get("zmax"), e["smooth_mpc"], e["nmc"], e["fmin"],
                e.get("shape", "cylinder"), e.get("los_kms", 1000.0))
    if verbose:
        print(f"environment: {e.get('shape', 'cylinder')} (+-{e.get('los_kms', 1000):g} km/s), tracer "
              f"{e['tracer']} ({len(D.keep)} galaxies), footprint {fp.area_deg2():.1f} deg2, radii {radii}",
              flush=True)
    own = label[D.keep]
    out = D.delta(centres[0], centres[1], centres[2], radii, own, centres[3])
    info = {"shape": D.shape, "los_kms": D.los_kms, "n_tracers": int(len(D.keep)),
            "footprint_deg2": float(fp.area_deg2())}

    if e.get("percentile", True):
        # reference: tracer galaxies, own group excluded, weighted as tracers
        rng = np.random.default_rng(11)
        nref = min(int(e.get("nref", 100000)), len(D.keep))
        ri = np.sort(rng.choice(len(D.keep), nref, replace=False))
        rows = D.keep[ri]
        ref = D.delta(ra[rows], dec[rows], z[rows], radii, own, own[ri])
        wr, zr = D.w[ri], z[rows]
        zc = np.asarray(centres[2], float)
        nb = max(1, nref // int(e.get("nref_bin", 2000)))
        edges = np.quantile(zr, np.linspace(0, 1, nb + 1))
        edges[0], edges[-1] = -np.inf, np.inf
        bi_r, bi_c = np.digitize(zr, edges[1:-1]), np.digitize(np.where(np.isfinite(zc), zc, 0), edges[1:-1])
        for R in radii:
            k = f"delta_ex_{R:g}"
            pct = np.full(len(zc), np.nan)
            for b in range(nb):
                m = (bi_r == b) & np.isfinite(ref[k])
                if not m.any():
                    continue
                o = np.argsort(ref[k][m])
                xs, cw = ref[k][m][o], np.cumsum(wr[m][o])
                cw = np.concatenate([[0], cw]) / cw[-1]
                mc = (bi_c == b) & np.isfinite(out[k])
                pct[mc] = 100 * cw[np.searchsorted(xs, out[k][mc], side="left")]
            out[f"pct_{R:g}"] = pct
        info["percentile"] = {"n_ref": nref, "n_zbins": nb, "z_edges": [float(x) for x in edges[1:-1]]}

    bc = [float(r) for r in (e.get("bias_correct") or []) if float(r) in radii]
    info["bias"] = []
    if bc:
        # volume-limited reference: complete to the top of the redshift range
        M = gal["R_MAG_ABS"].to_numpy(float)[D.keep]
        mref = e.get("bias_ref_absmag")
        if mref is None:
            top = D.ztr >= np.quantile(D.ztr, 0.98)
            mref = float(np.quantile(M[top], 0.995)) - 0.05
        wref = np.where(gal["R_MAG_ABS"].to_numpy(float) < mref, w, 0.0)
        Dref = Density(ra, dec, z, wref, fp, om, D.zmin, D.zmax, e["smooth_mpc"], e["nmc"], e["fmin"],
                       D.shape, D.los_kms)
        info["bias_ref"] = {"absmag_max": mref, "n": int(len(Dref.keep))}
        if verbose:
            print(f"  bias reference: M_r - 5 log h < {mref:.2f} ({len(Dref.keep)} galaxies)", flush=True)
    for R in bc:
        bfun, table = D.bias_curve(R, float(e.get("bias_zref", 0.1)), Dref, int(e.get("nrand", 100000)))
        b = bfun(np.asarray(centres[2], float))
        vl = Dref.delta(centres[0], centres[1], centres[2], [R], label[Dref.keep], centres[3])
        out[f"delta_vl_{R:g}"], out[f"delta_ex_vl_{R:g}"] = vl[f"delta_{R:g}"], vl[f"delta_ex_{R:g}"]
        out[f"nexp_vl_{R:g}"] = vl[f"nexp_{R:g}"]
        out[f"delta_bc_{R:g}"] = out[f"delta_{R:g}"] / b
        out[f"delta_ex_bc_{R:g}"] = out[f"delta_ex_{R:g}"] / b
        info["bias"].append(table)
        if verbose and table:
            print(f"  b(z)/b({table['z_ref']}) at R={R:g}: " +
                  " ".join(f"{a:.3f}:{b:.2f}" for a, b in zip(table["z"], table["b_rel_measured"])), flush=True)
    return out, info
