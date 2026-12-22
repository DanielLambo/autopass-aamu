"""Report 5.1 corridor / clearance estimator (v2).

Why v1 failed: it fitted walls to one 0.5 s sweep at a time. Low panels return only a few points per sweep, so v1 either
missed them or fitted the tall room walls behind. v2 differs in four ways:
  accumulate   use every sweep of the stop together (the robot is still, clouds are already in the odometry frame)
  height-aware nothing is discarded by a fixed 'wall' band: any return 8-150 cm above the floor is an obstacle, and each side
               reports its own height range, so a knee-high panel counts and is labelled as low
  innermost    take the NARROWEST pair of faces with empty space between them, not the best-supported pair
  self-check   the stop is split into halves and resampled; disagreement marks the entry 'measured, not trusted'

clearance(sweeps, pos, yaw, cfg) -> dict(width_cm, se_cm, trusted, reasons, sides, clearance_by_height_cm, ...)
sweeps: list of (N,3) arrays in the odometry frame. No tape value is used anywhere in this file."""
import json, math
from pathlib import Path
import numpy as np

CFG = dict(h_obst=[0.08, 1.5], u=[0.2, 4.5], v_abs=2.2, yaw_deg=[-25, 25, 1.0], bin_m=0.02, smooth_bins=3, face_half_m=0.05,
           u_bin_m=0.10, min_support_bins=4, min_face_pts=25, min_peak_frac=0.04, gap_m=[0.40, 2.0], ray_margin_m=0.05, min_overlap_m=0.30, end_skip_m=0.08,
           max_inside_frac=0.03, inside_margin_m=0.08, face_max_skew_deg=8.0, along_half_m=[0.15, 0.12, 0.10, 0.08, 0.06], boot=40, seed=0, split_tol_cm=5.0, boot_tol_cm=2.5,
           low_top_m=0.60, bands_m=[[0.08, 0.30], [0.30, 0.60], [0.60, 1.20]], floor=dict(u=[0.3, 2.5], v_abs=1.0, below=-0.03, min_pts=30))


def to_heading(P, pos, yaw):
    c, s = math.cos(yaw), math.sin(yaw); d = P[:, :2] - pos[:2]
    return np.c_[c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], P[:, 2] - pos[2]]


def floor_height(H, f):
    m = (H[:, 0] > f['u'][0]) & (H[:, 0] < f['u'][1]) & (np.abs(H[:, 1]) < f['v_abs']) & (H[:, 2] < f['below'])
    if m.sum() < f['min_pts']: return None
    z = H[m, 2]; h, e = np.histogram(z, np.arange(z.min(), z.max() + 0.02, 0.01)); return float(e[h.argmax()] + 0.005)


def _faces(X, th, cfg):
    """Lateral peaks at axis angle th: (offset, points, u-range) of faces that run along the axis."""
    c, s = math.cos(th), math.sin(th); a = c * X[:, 0] + s * X[:, 1]; b = -s * X[:, 0] + c * X[:, 1]
    e = np.arange(-cfg['v_abs'], cfg['v_abs'] + cfg['bin_m'], cfg['bin_m']); h = np.histogram(b, e)[0].astype(float)
    k = np.convolve(h, np.ones(cfg['smooth_bins']), 'same'); mid = (e[:-1] + e[1:]) / 2; out = []
    pk = np.flatnonzero((k >= cfg['min_face_pts']) & (k >= np.roll(k, 1)) & (k > np.roll(k, -1)))
    for i in pk:
        m = np.abs(b - mid[i]) < cfg['face_half_m']; ub = np.unique(np.floor(a[m] / cfg['u_bin_m']))
        if len(ub) >= cfg['min_support_bins']:
            lo, hi = np.percentile(a[m], [3, 97]); out.append((float(mid[i]), int(m.sum()), float(lo), float(hi), float(k[i]), float(b[m].std())))
    return a, b, out


def _runs_along(a, b, f, cfg):
    """Does the face really run along this axis? Free line fit started from a wide window: a slice cut across a skewed panel
    rotates onto the panel and shows its true slope, a real face stays put."""
    off, k = f[0], 0.0
    for half in cfg['along_half_m']:
        m = (np.abs(b - off - k * (a - (f[2] + f[3]) / 2)) < half) & (a > f[2] + cfg['end_skip_m']) & (a < f[3] + 0.05)   # same corner skip as _refine
        if m.sum() < 8: return False
        A = np.c_[np.ones(m.sum()), a[m] - (f[2] + f[3]) / 2]; off, k = np.linalg.lstsq(A, b[m], rcond=None)[0]
    return abs(k) <= math.tan(math.radians(cfg['face_max_skew_deg']))


def _find_pair(X, cfg):
    best = None; y0, y1, dy = cfg['yaw_deg']
    for th in np.radians(np.arange(y0, y1 + 1e-9, dy)):
        a, b, F = _faces(X, th, cfg)
        if len(F) < 2: continue
        ok = {}; top = max(f[4] for f in F); F = [f for f in F if f[4] >= cfg['min_peak_frac'] * top]
        for r in F:
            for l in F:
                w = l[0] - r[0]
                if not cfg['gap_m'][0] <= w <= cfg['gap_m'][1] : continue
                u0, u1 = max(l[2], r[2]), min(l[3], r[3])
                if u1 - u0 < cfg['min_overlap_m']: continue
                ray = -math.tan(th) * u0                                # where the robot's heading ray enters: it must go in between the faces
                if not r[0] + cfg['ray_margin_m'] < ray < l[0] - cfg['ray_margin_m']: continue
                m = (a > u0) & (a < u1); mg = cfg['inside_margin_m']
                inside = int((m & (b > r[0] + mg) & (b < l[0] - mg)).sum())
                if inside > cfg['max_inside_frac'] * (l[1] + r[1]): continue
                sharp = 1 / (l[5] + r[5])                              # tightest faces: axis parallel to them
                cand = dict(th=float(th), l=l, r=r, w=w, sharp=sharp, inside=inside, u=(u0, u1), pts=l[1] + r[1])
                # narrowest pair wins; among near-equal widths (within 8 cm) the sharpest, best-supported axis wins
                if best is None or w < best['w'] - 0.08 or (w < best['w'] + 0.08 and sharp * math.sqrt(cand['pts']) > best['sharp'] * math.sqrt(best['pts'])):
                    for f in (l, r):
                        if f[0] not in ok: ok[f[0]] = _runs_along(a, b, f, cfg)
                    if ok[l[0]] and ok[r[0]]: best = cand
    return best


def _refine(X, pair, cfg):
    c, s = math.cos(pair['th']), math.sin(pair['th']); a = c * X[:, 0] + s * X[:, 1]; b = -s * X[:, 0] + c * X[:, 1]
    L = {}
    for k in ('l', 'r'):
        off = pair[k][0]; k0 = 0.0; lo, hi = pair[k][2] + cfg['end_skip_m'], pair[k][3] + 0.05   # skip the corner: front-face returns tilt the fit
        for half in (0.08, 0.08, 0.07, 0.07, 0.06, 0.05, 0.04, 0.04):
            m = (np.abs(b - off - k0 * a) < half) & (a > lo) & (a < hi)
            if m.sum() < 8: return None
            A = np.c_[np.ones(m.sum()), a[m]]; off, k0 = np.linalg.lstsq(A, b[m], rcond=None)[0]
        lim = math.tan(math.radians(cfg['face_max_skew_deg'])); k0 = float(np.clip(k0, -lim, lim)); L[k] = (float(np.median(b[m] - k0 * a[m])), k0, m)
    u = np.linspace(*pair['u'], 21); w = (L['l'][0] + L['l'][1] * u - L['r'][0] - L['r'][1] * u) * math.cos((math.atan(L['l'][1]) + math.atan(L['r'][1])) / 2)
    return dict(width=float(w.min()), u_narrow=float(u[w.argmin()]), L=L, a=a, b=b)


def clearance(sweeps, pos, yaw, cfg=CFG):
    H = [to_heading(np.asarray(s, float), pos, yaw) for s in sweeps]; A = np.concatenate(H); fz = floor_height(A, cfg['floor'])
    if fz is None: return dict(width_cm=None, trusted=False, reasons=['no_floor'])
    def obst(h):
        z = h[:, 2] - fz; m = (z > cfg['h_obst'][0]) & (z < cfg['h_obst'][1]) & (h[:, 0] > cfg['u'][0]) & (h[:, 0] < cfg['u'][1]) & (np.abs(h[:, 1]) < cfg['v_abs']); return np.c_[h[m, :2], z[m]]
    S = [obst(h) for h in H]; X = np.concatenate(S); pair = _find_pair(X, cfg)
    if pair is None: return dict(width_cm=None, trusted=False, reasons=['no_pair'], n_pts=len(X))
    R = _refine(X, pair, cfg)
    if R is None: return dict(width_cm=None, trusted=False, reasons=['no_fit'])
    rng = np.random.default_rng(cfg['seed']); n = len(S); bw = []
    for _ in range(cfg['boot']):
        r = _refine(np.concatenate([S[i] for i in rng.integers(0, n, n)]), pair, cfg)
        if r: bw.append(r['width'] * 100)
    halves = []
    for h in (S[0::2], S[1::2]) if n > 1 else ():              # interleaved halves, each re-running the FULL search
        Xh = np.concatenate(h); p = _find_pair(Xh, dict(cfg, min_face_pts=max(8, cfg['min_face_pts'] // 2))); r = _refine(Xh, p, cfg) if p else None; halves.append(r['width'] * 100 if r else None)
    w = R['width'] * 100; se = float(np.std(bw, ddof=1)) if len(bw) > 5 else None; why = []
    if se is None or se > cfg['boot_tol_cm']: why.append('unstable_fit')
    if len(halves) < 2 or any(x is None or abs(x - w) > cfg['split_tol_cm'] for x in halves): why.append('halves_disagree')
    sides = {}
    for k, nm in (('l', 'left'), ('r', 'right')):
        z = X[R['L'][k][2], 2]; sides[nm] = dict(points=int(len(z)), top_m=float(np.percentile(z, 97)), bottom_m=float(np.percentile(z, 3)), low=bool(np.percentile(z, 97) < cfg['low_top_m']))
    by = {}
    mid = (R['L']['l'][0] + R['L']['r'][0]) / 2; m = (R['a'] > pair['u'][0]) & (R['a'] < pair['u'][1])
    for lo, hi in cfg['bands_m']:                              # nearest obstacle each side of the centre line, in that height band
        q = m & (X[:, 2] > lo) & (X[:, 2] < hi); b = R['b'][q]; l, r = b[b > mid], b[b < mid]
        by[f'{lo:.2f}-{hi:.2f}'] = float((np.percentile(l, 10) - np.percentile(r, 90)) * 100) if len(l) >= 10 and len(r) >= 10 else None
    return dict(width_cm=w, se_cm=se, halves_cm=halves, trusted=not why, reasons=why or ['ok'], axis_deg=math.degrees(pair['th']), overlap_m=list(pair['u']), range_m=pair['u'][0],
                sides=sides, low_obstacle=sides['left']['low'] or sides['right']['low'], clearance_by_height_cm=by, floor_z=fz, n_sweeps=n, n_pts=len(X))


if __name__ == '__main__': print(json.dumps(CFG, indent=1))
