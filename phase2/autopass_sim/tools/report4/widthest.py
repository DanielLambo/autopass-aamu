"""Report 4 width estimator (frozen via results/report4/config.json).

Input per sweep: real deskewed points (odom frame, padding removed) from N consecutive messages, plus the
odom base pose at the sweep's middle message. Work in a 'heading frame': origin at the base, u along the
odom yaw, v to the left, h = height above the locally estimated floor.

mode 'gap'      facing-wall gap: RANSAC a vertical plane whose normal is within `max_normal_deg` of the
                heading, take points within `slab_half_m` (doorway depth) of it in the height band, project them on the wall
                direction, drop isolated points, width = largest gap that overlaps |s| <= window_m.
mode 'corridor' two side walls: per side, sequential RANSAC for vertical planes running within
                `max_dir_deg` of the heading; keep the innermost; width = min perpendicular distance
                between the two lines over the u-range both support.

Returns dict(width=None on a miss, d=range used for sigma(d), reason=...).
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE.parent.parent / 'results/report4/config.json'


def load_config(path=CONFIG_PATH):
    return json.loads(Path(path).read_text())


def yaw_of(q):
    x, y, z, w = q
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def heading_frame(P, pos, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    d = P[:, :2] - pos[:2]
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], P[:, 2]]


def floor_z(H, cfg):
    """Mode of z (1 cm bins) among points in the floor search box below the base."""
    f = cfg['floor']
    m = (H[:, 0] > f['u_min']) & (H[:, 0] < f['u_max']) & (np.abs(H[:, 1]) < f['v_abs']) & (H[:, 2] < f['z_below_base'])
    if m.sum() < f['min_pts']:
        return None
    z = H[m, 2]
    h, e = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.02, 0.01))
    return float(e[h.argmax()] + 0.005)


def voxel2d(X, vox):
    k = np.floor(X / vox).astype(np.int64)
    _, i = np.unique(k, axis=0, return_index=True)
    return X[np.sort(i)]


def ransac_line(X, thr, iters, rng, dir_ok):
    """2D line by RANSAC with an orientation constraint. Returns (n, c, inlier mask) with n.x + c = 0, |n|=1."""
    best, bestn = None, 0
    N = len(X)
    if N < 2:
        return None
    for _ in range(iters):
        i, j = rng.choice(N, 2, replace=False)
        d = X[j] - X[i]
        L = np.hypot(*d)
        if L < 0.05:
            continue
        d = d / L
        if not dir_ok(d):
            continue
        n = np.array([-d[1], d[0]])
        inl = np.abs(X @ n - n @ X[i]) < thr
        k = int(inl.sum())
        if k > bestn:
            best, bestn = (n, -n @ X[i], inl), k
    if best is None:
        return None
    # least-squares refit on inliers (total least squares), twice
    n, c, inl = best
    for _ in range(2):
        Q = X[inl]
        m = Q.mean(0)
        _, _, Vt = np.linalg.svd(Q - m, full_matrices=False)
        n = Vt[1]
        c = -n @ m
        inl = np.abs(X @ n + c) < thr
    return n, c, inl


def _band(H, fz, cfg, box):
    h = H[:, 2] - fz
    b = cfg['band_m']
    m = (h > b[0]) & (h < b[1]) & (H[:, 0] > box['u_min']) & (H[:, 0] < box['u_max']) & (np.abs(H[:, 1]) < box['v_abs'])
    return H[m, :2]


def estimate(P, pos, q, mode, cfg, rng=None):
    rng = rng or np.random.default_rng(cfg['seed'])
    yaw = yaw_of(q)
    H = heading_frame(P.astype(np.float64), pos, yaw)
    fz = floor_z(np.c_[H[:, :2], P[:, 2] - pos[2]], cfg)   # floor search in base-relative z
    if fz is None:
        return dict(width=None, reason='no_floor')
    H[:, 2] = P[:, 2] - pos[2]
    if mode == 'gap':
        return _gap(H, fz, cfg, rng)
    if mode == 'corridor':
        return _corridor(H, fz, cfg, rng)
    raise ValueError(mode)


def _gap(H, fz, cfg, rng):
    g = cfg['gap']
    X = _band(H, fz, cfg, g['box'])
    if len(X) < g['min_wall_inliers']:
        return dict(width=None, reason='few_points')
    Xv = voxel2d(X, cfg['voxel_m'])
    cmax = np.cos(np.radians(90 - g['max_normal_deg']))   # wall direction must be within max_normal of lateral
    fit = ransac_line(Xv, cfg['ransac_thr_m'], cfg['ransac_iters'], rng, lambda d: abs(d[0]) <= cmax)
    if fit is None or fit[2].sum() < g['min_wall_inliers']:
        return dict(width=None, reason='no_wall')
    n, c, _ = fit
    if n[0] < 0:
        n, c = -n, -c                       # normal points away from robot: n.x + c = distance ahead
    dist = X @ n + c
    t = np.array([-n[1], n[0]])             # along-wall direction (left-ish)
    if t[1] < 0:
        t = -t
    foot = -c * n                           # foot of perpendicular from robot
    ray_hit = np.array([-c / n[0], 0.0])    # heading ray meets plane
    s0 = (ray_hit - foot) @ t
    S = np.sort((X[np.abs(dist) < g['slab_half_m']] - foot) @ t - s0)
    if len(S) < g['min_slab_pts']:
        return dict(width=None, reason='few_slab_pts', d=float(-c))
    # drop isolated points: fewer than k neighbours within r along the wall
    r, k = g['iso_radius_m'], g['iso_min_neighbours']
    lo = np.searchsorted(S, S - r)
    hi = np.searchsorted(S, S + r, side='right')
    S = S[(hi - lo - 1) >= k]
    if len(S) < 2:
        return dict(width=None, reason='few_slab_pts', d=float(-c))
    gaps = np.diff(S)
    a, b = S[:-1], S[1:]
    ok = (gaps >= g['min_gap_m']) & (gaps <= g['max_gap_m']) & (b >= -g['window_m']) & (a <= g['window_m'])
    if not ok.any():
        return dict(width=None, reason='no_gap', d=float(-c))
    i = np.flatnonzero(ok)[np.argmax(gaps[ok])]
    return dict(width=float(gaps[i]), d=float(-c), left=float(b[i]), right=float(a[i]),
                n_wall=int(fit[2].sum()), wall_angle_deg=float(np.degrees(np.arctan2(n[1], n[0]))), reason='ok')


def _corridor(H, fz, cfg, rng):
    k = cfg['corridor']
    X = _band(H, fz, cfg, k['box'])
    cmin = np.cos(np.radians(k['max_dir_deg']))
    # sequential RANSAC over all band points; remove a wider band around each line so its noise tail
    # cannot come back as a spurious parallel 'sub-line'
    Y = voxel2d(X, cfg['voxel_m'])
    cands = []
    for _ in range(k['max_lines']):
        if len(Y) < k['min_wall_inliers']:
            break
        fit = ransac_line(Y, cfg['ransac_thr_m'], cfg['ransac_iters'], rng, lambda d: abs(d[0]) >= cmin)
        if fit is None or fit[2].sum() < k['min_wall_inliers']:
            break
        n, c, inl = fit
        Q = Y[inl]
        cands.append(dict(n=n, c=c, umin=float(Q[:, 0].min()), umax=float(Q[:, 0].max()), n_inl=int(inl.sum())))
        Y = Y[np.abs(Y @ n + c) >= k['removal_m']]
    if not cands:
        return dict(width=None, reason='no_wall_L')
    # side = sign of the robot-to-line distance, normal oriented to the left of the dominant wall direction
    t0 = np.array([cands[0]['n'][1], -cands[0]['n'][0]]); t0 *= np.sign(t0[0])
    left = np.array([-t0[1], t0[0]])
    for z in cands:
        z['off'] = float(-(z['c'] if z['n'] @ left > 0 else -z['c']))   # n.x + c = 0 -> distance from origin along n
    lines = {}
    for side, sgn in (('L', 1), ('R', -1)):
        cs = [z for z in cands if sgn * z['off'] > k['v_min']]
        if not cs:
            return dict(width=None, reason=f'no_wall_{side}')
        lines[side] = min(cs, key=lambda z: abs(z['off']))          # innermost on that side
    L, R = lines['L'], lines['R']
    u0, u1 = max(L['umin'], R['umin']), min(L['umax'], R['umax'])
    if u1 - u0 < k['min_overlap_m']:
        return dict(width=None, reason='no_overlap', d=float(u0))
    # mean wall direction; width measured perpendicular to it
    tl = np.array([L['n'][1], -L['n'][0]]); tl *= np.sign(tl[0])
    tr = np.array([R['n'][1], -R['n'][0]]); tr *= np.sign(tr[0])
    t = (tl + tr) / np.linalg.norm(tl + tr)
    nperp = np.array([-t[1], t[0]])
    us = np.linspace(u0, u1, 25)

    def v_on(line, u):                                           # point on line at heading coordinate u
        n, c = line['n'], line['c']
        return (-c - n[0] * u) / n[1]
    pl = np.c_[us, v_on(L, us)]
    pr = np.c_[us, v_on(R, us)]
    # distance between the two lines along nperp, at each station: project station points onto nperp
    w = []
    for a in pl:
        # intersection of line through a along nperp with right line
        n, c = R['n'], R['c']
        den = n @ nperp
        if abs(den) < 1e-9:
            continue
        lam = -(n @ a + c) / den
        w.append(abs(lam))
    if not w:
        return dict(width=None, reason='degenerate')
    w = np.array(w)
    return dict(width=float(w.min()), d=float(u0), u_narrow=float(us[np.argmin(w)]), overlap=[float(u0), float(u1)],
                n_wall=[L['n_inl'], R['n_inl']], reason='ok')


# ---------------------------------------------------------------- bag access

class Bag:
    def __init__(self, npz):
        z = np.load(npz)
        self.pts, self.off, self.tc = z['pts'], z['off'], z['tc']
        self.to, self.p, self.q = z['to'], z['p'], z['q']

    def sweeps(self, t0, t1, n_msgs):
        """Consecutive non-overlapping sweeps of n_msgs messages fully inside [t0, t1] (relative bag time)."""
        i0, i1 = np.searchsorted(self.tc, [t0, t1])
        for a in range(i0, i1 - n_msgs + 1, n_msgs):
            b = a + n_msgs
            tm = self.tc[(a + b - 1) // 2]
            j = int(np.clip(np.searchsorted(self.to, tm), 0, len(self.to) - 1))
            yield tm, self.pts[self.off[a]:self.off[b]], self.p[j], self.q[j]

    def speed(self, dt=0.5):
        t = np.arange(0, self.to[-1], dt)
        P = np.stack([np.interp(t, self.to, self.p[:, k]) for k in range(2)], 1)
        v = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1) / dt]
        return t, v, P
