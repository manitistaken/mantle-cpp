"""A small exact ray tracer for panel (b) of Figure 3 (plot_schematic_proposal.py).

matplotlib's 3D axes have no lighting, shadows or true perspective, so the panel is rendered
here and shown as an image. Geometry is analytic (no meshing): the curved facade is the
cylinder of panel (a), with a curtain-wall texture; the proposal distribution is a continuous
Gaussian density (the_method.Building.proposal_frame) rendered as a participating medium; the
principal axes are rods through its centre, the proposals spheres.

  * perspective pinhole camera, 2x2 supersampling;
  * Lambert + ambient + Blinn specular shading, one directional light;
  * shadows: shadow rays to the light; the Gaussian attenuates them by its exact line integral;
  * distance fog towards white.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-6


def _norm(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _sphere(o, d, c, r):
    oc = o - c
    b = np.einsum("ij,ij->i", oc, d)
    cc = np.einsum("ij,ij->i", oc, oc) - r * r
    disc = b * b - cc
    ok = disc >= 0
    s = np.sqrt(np.where(ok, disc, 0))
    t = np.where(ok & (-b - s > EPS), -b - s, np.inf)
    return t


def _ellipsoid(o, d, c, R, radii):
    """Entry and exit distances (inf where missed). R: columns = axes."""
    op = ((o - c) @ R) / radii
    dp = (d @ R) / radii
    a = np.einsum("ij,ij->i", dp, dp)
    b = np.einsum("ij,ij->i", op, dp)
    cc = np.einsum("ij,ij->i", op, op) - 1
    disc = b * b - a * cc
    ok = disc >= 0
    s = np.sqrt(np.where(ok, disc, 0))
    t1, t2 = (-b - s) / a, (-b + s) / a
    t1 = np.where(ok, np.maximum(t1, 0), np.inf)
    t2 = np.where(ok & (t2 > EPS), t2, np.inf)
    t1 = np.where(np.isfinite(t2), t1, np.inf)
    return t1, t2


def _rod(o, d, c, axis, half, r):
    w = o - c
    da, wa = d @ axis, w @ axis
    dp, wp = d - da[:, None] * axis, w - wa[:, None] * axis
    A = np.einsum("ij,ij->i", dp, dp)
    B = np.einsum("ij,ij->i", dp, wp)
    C = np.einsum("ij,ij->i", wp, wp) - r * r
    disc = B * B - A * C
    ok = (disc >= 0) & (A > 1e-12)
    t = (-B - np.sqrt(np.where(ok, disc, 0))) / np.where(A > 1e-12, A, 1)
    ok &= t > EPS
    ok &= np.abs(wa + t * da) <= half
    return np.where(ok, t, np.inf)


def _facade(o, d, R, xb, z0, z1):
    """Outer surface of the vertical cylinder x^2 + (y + R)^2 = R^2, |x| <= xb, z0 <= z <= z1."""
    ox, oy = o[:, 0], o[:, 1] + R
    dx, dy = d[:, 0], d[:, 1]
    A = dx * dx + dy * dy
    B = ox * dx + oy * dy
    C = ox * ox + oy * oy - R * R
    disc = B * B - A * C
    ok = (disc >= 0) & (A > 1e-12)
    t = (-B - np.sqrt(np.where(ok, disc, 0))) / np.where(A > 1e-12, A, 1)
    p = o + t[:, None] * d
    ok &= (t > EPS) & (np.abs(p[:, 0]) <= xb) & (p[:, 2] >= z0) & (p[:, 2] <= z1)
    return np.where(ok, t, np.inf)


def _gauss_line(x, dirs, c, R, radii):
    """Integral over s >= 0 of exp(-m^2/2) along x + s*dir, m = Mahalanobis distance of the
    Gaussian (centre c, frame R, sigmas radii). Exact: the exponent is quadratic in s."""
    from scipy.special import erfc
    X = ((x - c) @ R) / radii
    A = (dirs @ R) / radii
    a = np.einsum("ij,ij->i", A, A)
    b = np.einsum("ij,ij->i", X, A)
    cc = np.einsum("ij,ij->i", X, X)
    return np.exp(-0.5 * np.maximum(cc - b * b / a, 0)) * np.sqrt(np.pi / (2 * a)) * erfc(b / np.sqrt(2 * a))


def _curtain_wall(q, fc):
    """Facade texture: floor spandrels, glass bays, mullions; optional tint where v sees."""
    R = fc["R"]
    u = R * np.arctan2(q[:, 0], q[:, 1] + R)
    zz = np.mod(q[:, 2] - fc.get("z_off", 0.0), fc["floor"])
    sp = zz < fc["spandrel"]
    col = np.where(sp[:, None], np.asarray(fc["spandrel_colour"]), np.asarray(fc["glass_colour"]))
    mull = (np.abs(u - np.round(u / fc["bay"]) * fc["bay"]) < 0.05) & ~sp
    edge = (np.abs(zz - fc["spandrel"]) < 0.045) | (zz < 0.045)
    col[mull | edge] = fc["frame_colour"]
    return col, sp


def _fog(col, t, fog):
    if not fog:
        return col
    f = fog["fmax"] * (1 - np.exp(-np.maximum(t - fog["t0"], 0) / fog["ell"]))
    return col * (1 - f)[:, None] + f[:, None]


def render(cam, scene, light_dir, ss=2, chunk=400_000):
    """Ray-trace the scene; an (h, w, 3) image in [0, 1]. scene keys:
      facade  : R, xb, z0, z1 + curtain-wall texture keys (floor, spandrel, bay, z_off, *_colour)
      cloud   : c, R, radii (sigmas), colour, rho (extinction at the centre, 1/m), k_light,
                ambient, diffuse, n_samples, extent (in sigma), on_objects (cloud strength in
                front of drawn objects)  -- a continuous Gaussian density
      plane   : c, normal, radius, alpha, colour, mark (shadow-mark strength), rim (edge width)
      rods    : [(c, axis, half, r, colour)];  spheres: [(c, r, colour)]
      lines, dots : like rods and spheres, but cast no shadow and are not fogged
      fog     : t0, ell, fmax  (blend to white with distance beyond t0)"""
    L = _norm(np.asarray(light_dir, float))
    D = cam.rays(ss)
    out = np.empty((len(D), 3))
    fc, cl, pl, fog = scene["facade"], scene["cloud"], scene.get("plane"), scene.get("fog")
    sph = scene["spheres"]
    for s0 in range(0, len(D), chunk):
        d = D[s0:s0 + chunk]
        n_ = len(d)
        o = np.broadcast_to(cam.eye, d.shape).copy()
        # ---- nearest opaque surface ------------------------------------------------
        best = np.full(n_, np.inf)
        kind = np.full(n_, -1)
        tf = _facade(o, d, fc["R"], fc["xb"], fc["z0"], fc["z1"])
        m = tf < best
        best[m], kind[m] = tf[m], 0
        for i, (c, ax, half, r, _) in enumerate(scene["rods"]):
            t = _rod(o, d, c, ax, half, r)
            m = t < best
            best[m], kind[m] = t[m], 100 + i
        for i, (c, r, _) in enumerate(sph):
            t = _sphere(o, d, c, r)
            m = t < best
            best[m], kind[m] = t[m], 1000 + i
        for i, (c, ax, half, r, _) in enumerate(scene.get("lines", [])):    # drawn, cast no shadow
            t = _rod(o, d, c, ax, half, r)
            m = t < best
            best[m], kind[m] = t[m], 5000 + i
        for i, (c, r, _) in enumerate(scene.get("dots", [])):               # spheres that cast no shadow
            t = _sphere(o, d, c, r)
            m = t < best
            best[m], kind[m] = t[m], 6000 + i
        hit = kind >= 0
        p = o + np.where(hit, best, 0)[:, None] * d
        nrm = np.zeros((n_, 3))
        base = np.ones((n_, 3))
        glass = np.zeros(n_, bool)
        hf = kind == 0
        if hf.any():
            q = p[hf]
            nrm[hf] = _norm(np.c_[q[:, 0], q[:, 1] + fc["R"], np.zeros(len(q))])
            base[hf], sp = _curtain_wall(q, fc)
            glass[np.flatnonzero(hf)[~sp]] = True
        for i, (c, ax, half, r, colr) in enumerate(scene["rods"]):
            mk = kind == 100 + i
            if mk.any():
                w = p[mk] - c
                nrm[mk] = _norm(w - (w @ ax)[:, None] * ax)
                base[mk] = colr
        for i, (c, r, colr) in enumerate(sph):
            mk = kind == 1000 + i
            if mk.any():
                nrm[mk] = _norm(p[mk] - c)
                base[mk] = colr
        for i, (c, ax, half, r, colr) in enumerate(scene.get("lines", [])):
            mk = kind == 5000 + i
            if mk.any():
                w = p[mk] - c
                nrm[mk] = _norm(w - (w @ ax)[:, None] * ax)
                base[mk] = colr
        for i, (c, r, colr) in enumerate(scene.get("dots", [])):
            mk = kind == 6000 + i
            if mk.any():
                nrm[mk] = _norm(p[mk] - c)
                base[mk] = colr
        nrm[hit] *= np.where(np.einsum("ij,ij->i", nrm[hit], d[hit]) > 0, -1, 1)[:, None]
        # ---- shadows on opaque surfaces: rods, spheres, and the cloud (exact Gaussian integral)
        sh = np.ones(n_)
        if hit.any():
            so = p[hit] + nrm[hit] * 1e-3
            sd = np.broadcast_to(L, so.shape).copy()
            blocked = np.zeros(len(so), bool)
            for c, ax, half, r, _ in scene["rods"]:
                blocked |= np.isfinite(_rod(so, sd, c, ax, half, r))
            for c, r, _ in sph:
                blocked |= np.isfinite(_sphere(so, sd, c, r))
            tau = cl["k_light"] * cl["rho"] * _gauss_line(so, sd, cl["c"], cl["R"], cl["radii"])
            if "on_objects" in cl:                        # the cloud shades the facade only, not the objects
                tau = np.where(kind[hit] == 0, tau, 0.0)
            sh[hit] = np.where(blocked, 0.0, np.exp(-tau))
        lam = np.clip(nrm @ L, 0, 1)
        spec = np.clip(np.einsum("ij,ij->i", nrm, _norm(L - d)), 0, 1)
        spec = np.where(glass, 0.10 * spec ** 12, 0.18 * spec ** 40)
        opaque = base * (0.45 + 0.55 * lam * sh)[:, None] + (spec * sh)[:, None]
        opaque[~hit] = 1.0
        fogged = hit & (kind < 5000)                      # pins ("lines") are not fogged: they must stay legible
        opaque[fogged] = _fog(opaque[fogged], best[fogged], fog)
        # ---- translucent plane through v (with faint shadow marks of the spheres) --------
        tp = np.full(n_, np.inf)
        palpha, pcol = np.zeros(n_), np.ones((n_, 3))
        if pl is not None:
            pn = np.asarray(pl["normal"], float)
            den = d @ pn
            t = np.where(np.abs(den) > 1e-9, ((pl["c"] - o) @ pn) / np.where(np.abs(den) > 1e-9, den, 1), np.inf)
            q = o + np.where(np.isfinite(t), t, 0)[:, None] * d
            rr = np.linalg.norm(q - pl["c"] - ((q - pl["c"]) @ pn)[:, None] * pn, axis=1)
            mp = (t > EPS) & (t < best) & (rr <= pl["radius"])
            tp[mp] = t[mp]
            qm = q[mp]
            a = np.full(len(qm), pl["alpha"])
            col = np.tile(np.asarray(pl["colour"], float), (len(qm), 1))
            rim = rr[mp] > pl["radius"] - pl.get("rim", 0.0)          # a thin edge so the disc reads as a disc
            col[rim] *= 0.55
            a[rim] = np.maximum(a[rim], 0.75)
            mark = np.zeros(len(qm))
            for c, r, _ in sph:                           # where each sphere projects along the light
                w = c - qm
                dist = np.linalg.norm(w - (w @ L)[:, None] * L, axis=1)
                mark = np.maximum(mark, np.exp(-(dist / (1.1 * r)) ** 2))
            col *= (1 - pl["mark"] * mark)[:, None]
            a = np.maximum(a, a * (1 + 2.5 * mark) * (a > 0))
            palpha[mp] = np.clip(a, 0, 1)
            pcol[mp] = _fog(col, t[mp], fog)
        # ---- front-to-back compositing: cloud samples, the plane layer, then the opaque hit --
        acc = np.zeros((n_, 3))
        T = np.ones(n_)
        pending = np.isfinite(tp)
        ext = cl.get("extent", 3.2)
        e1, e2 = _ellipsoid(o, d, cl["c"], cl["R"], cl["radii"] * ext)
        mc = np.flatnonzero(np.isfinite(e1) & (e1 < best))
        # cloud strength per ray: full in front of the facade / background, `on_objects` in front of a
        # drawn object (proposal, axis, line), so the cloud tints what is behind it but never hides objects
        dens = np.where(kind >= 100, cl.get("on_objects", 1.0), 1.0)
        if mc.size:
            oc, dc = o[mc], d[mc]
            t0 = e1[mc]
            t1 = np.minimum(e2[mc], best[mc])
            ns = cl.get("n_samples", 56)
            dt = (t1 - t0) / ns
            Lb = np.broadcast_to(L, dc.shape).copy()
            alb = np.asarray(cl["colour"], float)
            for k in range(ns):
                tb = t0 + (k + 1) * dt
                ins = pending[mc] & (tp[mc] <= tb)
                if ins.any():
                    ii = mc[ins]
                    acc[ii] += (T[ii] * palpha[ii])[:, None] * pcol[ii]
                    T[ii] *= 1 - palpha[ii]
                    pending[ii] = False
                tm = t0 + (k + 0.5) * dt
                x = oc + tm[:, None] * dc
                X = ((x - cl["c"]) @ cl["R"]) / cl["radii"]
                rho = cl["rho"] * np.exp(-0.5 * np.einsum("ij,ij->i", X, X))
                a = 1 - np.exp(-rho * dt * dens[mc])
                live = a > 1e-5
                if not live.any():
                    continue
                tl = np.exp(-cl["k_light"] * cl["rho"] * _gauss_line(x[live], Lb[live], cl["c"], cl["R"], cl["radii"]))
                emit = alb * (cl["ambient"] + cl["diffuse"] * tl)[:, None]
                emit = _fog(emit, tm[live], fog)
                ii = mc[live]
                acc[ii] += (T[ii] * a[live])[:, None] * emit
                T[ii] *= 1 - a[live]
        ii = np.flatnonzero(pending)
        acc[ii] += (T[ii] * palpha[ii])[:, None] * pcol[ii]
        T[ii] *= 1 - palpha[ii]
        out[s0:s0 + chunk] = np.clip(acc + T[:, None] * opaque, 0, 1)
    img = out.reshape(cam.h * ss, cam.w * ss, 3)
    return img.reshape(cam.h, ss, cam.w, ss, 3).mean(axis=(1, 3))


class Camera:
    def __init__(self, eye, target, up, fov_deg, width, height):
        self.eye = np.asarray(eye, float)
        self.f = _norm(np.asarray(target, float) - self.eye)
        self.r = _norm(np.cross(self.f, up))
        self.u = np.cross(self.r, self.f)
        self.w, self.h = width, height
        self.th = np.tan(np.radians(fov_deg) / 2)
        self.aspect = width / height

    def rays(self, ss=2):
        ys, xs = np.mgrid[0:self.h * ss, 0:self.w * ss]
        x = ((xs + 0.5) / (self.w * ss) * 2 - 1) * self.th * self.aspect
        y = (1 - (ys + 0.5) / (self.h * ss) * 2) * self.th
        d = self.f + x[..., None] * self.r + y[..., None] * self.u
        return _norm(d.reshape(-1, 3))

    def project(self, p):
        """World point -> pixel (x, y) in the final image (origin top-left)."""
        v = np.asarray(p, float) - self.eye
        z = v @ self.f
        x = (v @ self.r) / z / (self.th * self.aspect)
        y = (v @ self.u) / z / self.th
        return (x + 1) / 2 * self.w, (1 - y) / 2 * self.h
