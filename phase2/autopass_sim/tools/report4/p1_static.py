"""P1: static noise from static_* bags with the FROZEN estimator.

Per still segment: per-sweep width mean, bias vs tape, SD, lag-1 autocorrelation; wall-plane point scatter vs
range; sigma_w(d) = a d^p; phi; bias bound B.  -> results/report4/p1.json, fig_sigma_range.png
"""
import csv, json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from widthest import Bag, estimate, load_config, floor_z, heading_frame, yaw_of
from common import quat_to_R

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/report4'
DATA = Path.home() / 'autopass/data/2026-12-17'
cfg = load_config()
assert cfg['status'] == 'FROZEN'
GT = {r['id']: r for r in csv.DictReader(open(DATA / 'ground_truth.csv'))}
STATIC = {'static_F01': 'F01'}           # static_F02 not downloaded


def still_segments(b, c):
    t, v, _ = b.speed(cfg['stops']['speed_dt_s'])
    still = v < c['speed_thr_mps']
    segs, i = [], 0
    while i < len(t):
        if still[i]:
            j = i
            while j + 1 < len(t) and still[j + 1]:
                j += 1
            if t[j] - t[i] >= c['min_dur_s']:
                segs.append((t[i] + c['trim_s'], t[j] - c['trim_s']))
            i = j + 1
        else:
            i += 1
    return segs


def lag1(x):
    x = np.asarray(x, float)
    x = x - x.mean()
    return float((x[:-1] * x[1:]).sum() / (x * x).sum())


def plane_scatter(b, t0, t1, rng):
    """Vertical planes in the segment stack; residuals of points within the window vs range from the lidar."""
    i0, i1 = np.searchsorted(b.tc, [t0, t1])
    P = b.pts[b.off[i0]:b.off[i1]].astype(float)
    j = np.searchsorted(b.to, (t0 + t1) / 2)
    pos, R = b.p[j], quat_to_R(*b.q[j])
    lidar = pos + R @ np.array(cfg['lidar_offset_base_m'])
    H = heading_frame(P, pos, yaw_of(b.q[j]))
    fz = floor_z(np.c_[H[:, :2], P[:, 2] - pos[2]], cfg) + pos[2]
    h = P[:, 2] - fz
    P = P[(h > cfg['band_m'][0]) & (h < 2.0)]
    k = np.floor(P / 0.02).astype(np.int64)
    _, ui = np.unique(k, axis=0, return_index=True)
    V = P[ui]
    win = cfg['scatter']['plane_window_m']
    res, rngs, planes = [], [], []
    for _ in range(6):
        if len(V) < 500:
            break
        best = None
        for _ in range(400):
            s = V[rng.choice(len(V), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
            if nn < 1e-9 or abs(n[2] / nn) > 0.2:
                continue
            n /= nn
            inl = np.abs((V - s[0]) @ n) < 0.02
            if best is None or inl.sum() > best[2].sum():
                best = (n, s[0], inl)
        if best is None or best[2].sum() < 300:
            break
        n, p0, inl = best
        # LS refit on raw points within the window, then residuals
        for _ in range(2):
            m = np.abs((P - p0) @ n) < win
            Q = P[m]; c = Q.mean(0)
            _, _, Vt = np.linalg.svd(Q - c, full_matrices=False); n, p0 = Vt[2], c
        m = np.abs((P - p0) @ n) < win
        r = (P[m] - p0) @ n
        res.append(r); rngs.append(np.linalg.norm(P[m] - lidar, axis=1))
        planes.append(dict(n_pts=int(m.sum()), normal=n.round(3).tolist(), range_med=float(np.median(rngs[-1]))))
        V = V[np.abs((V - p0) @ n) >= 0.05]
    return np.concatenate(res), np.concatenate(rngs), planes


def main():
    rng = np.random.default_rng(cfg['seed'])
    segs_out, all_res, all_rng = [], [], []
    for bag, fid in STATIC.items():
        b = Bag(DATA / 'cache' / f'{bag}.npz')
        tape = float(GT[fid]['mean_cm'])
        segs = still_segments(b, cfg['static_segments'])
        rows = []
        for (t0, t1) in segs:
            R = [estimate(P, pos, q, 'gap', cfg) for tm, P, pos, q in b.sweeps(t0, t1, cfg['sweep_msgs'])]
            w = np.array([r['width'] * 100 if r['width'] is not None else np.nan for r in R])
            d = np.nanmean([r.get('d', np.nan) for r in R])
            ok = np.isfinite(w)
            res, rg, planes = plane_scatter(b, t0, t1, rng)
            all_res.append(res); all_rng.append(rg)
            rows.append(dict(bag=bag, feature=fid, t=[round(t0, 1), round(t1, 1)], d_m=float(d), n_sweeps=len(R),
                             n_detected=int(ok.sum()), mean_cm=float(np.nanmean(w)), sd_cm=float(np.nanstd(w, ddof=1)),
                             phi=lag1(w[ok]), tape_cm=tape, bias_cm=float(np.nanmean(w) - tape),
                             min_cm=float(np.nanmin(w)), max_cm=float(np.nanmax(w)), planes=planes, widths_cm=w.round(2).tolist()))
        # label by distance: nearest = 1m, then 2m, 3m
        for lab, r in zip(['1m', '2m', '3m'], sorted(rows, key=lambda r: r['d_m'])):
            r['label'] = lab
            r['role'] = 'dev' if (bag == cfg['dev_segment']['bag'] and lab == cfg['dev_segment']['segment']) else 'held-out'
        segs_out += rows
    # scatter vs range
    res, rg = np.concatenate(all_res), np.concatenate(all_rng)
    tuesday = {'<2 m': 0.78, '2-4 m': 1.75, '4-8 m': 2.70}
    edges = cfg['scatter']['range_bins_m']
    scat = []
    for lo, hi, lab in zip(edges[:-1], edges[1:], ['<2 m', '2-4 m', '4-8 m']):
        m = (rg >= lo) & (rg < hi)
        scat.append(dict(bin=lab, lo=lo, hi=hi, n=int(m.sum()), std_cm=float(res[m].std() * 100) if m.sum() > 50 else None,
                         mad_sigma_cm=float(1.4826 * np.median(np.abs(res[m] - np.median(res[m]))) * 100) if m.sum() > 50 else None,
                         tuesday_cm=tuesday[lab]))
    fine = np.arange(0.5, 8.01, 0.5)
    fb = []
    for lo, hi in zip(fine[:-1], fine[1:]):
        m = (rg >= lo) & (rg < hi)
        if m.sum() > 200:
            fb.append((float(np.median(rg[m])), float(res[m].std() * 100), int(m.sum())))
    fb = np.array(fb)
    ps, ls = np.polyfit(np.log(fb[:, 0]), np.log(fb[:, 1]), 1)
    scatter_fit = dict(a=float(np.exp(ls)), p=float(ps), note='point scatter (cm) vs range from lidar (m), log-log LS over 0.5 m bins')
    # width sigma model
    d = np.array([r['d_m'] for r in segs_out]); s = np.array([r['sd_cm'] for r in segs_out])
    if len(d) >= 2:
        p, la = np.polyfit(np.log(d), np.log(s), 1); a = float(np.exp(la))
    else:
        p, a = 0.0, float(s[0])
    sigma_fit = dict(a=a, p=float(p), n_points=len(d), note='per-sweep width SD (cm) vs base-to-wall distance d (m); exact with 2 points')
    phi = float(np.clip(np.mean([r['phi'] for r in segs_out]), 0, 0.95))
    B = float(max(abs(r['bias_cm']) for r in segs_out))
    out = dict(segments=segs_out, scatter_bins=scat, scatter_fine=fb.round(3).tolist(), scatter_fit=scatter_fit,
               sigma_w_fit=sigma_fit, phi=phi, B_cm=B,
               B_note=f'max |bias| over {len(segs_out)} static segments of {len(STATIC)} feature(s) (F01 only; static_F02 not available; the 2m segment is the dev segment)')
    json.dump(out, open(OUT / 'p1.json', 'w'), indent=1)
    # figure
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(fb[:, 0], fb[:, 1], 'o', color='#257de0', label='this data (static_F01, both segments)')
    xx = np.linspace(0.4, 8, 100)
    ax[0].plot(xx, scatter_fit['a'] * xx ** scatter_fit['p'], '-', color='#257de0', alpha=.6,
               label=f"fit {scatter_fit['a']:.2f}·r^{scatter_fit['p']:.2f}")
    for (lo, hi), v in zip([(0.5, 2), (2, 4), (4, 8)], tuesday.values()):
        ax[0].hlines(v, lo, hi, color='#f47230', lw=2, label='Tuesday test30c' if lo == 0.5 else None)
    ax[0].set_xlabel('range from lidar (m)'); ax[0].set_ylabel('wall-plane point scatter, 1σ (cm)'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
    ax[0].set_title('Point scatter vs range (robot lying still)')
    ax[1].plot(d, s, 's', color='#257de0', ms=8, label='per-sweep width SD, static segments')
    for r in segs_out:
        ax[1].annotate(r['label'], (r['d_m'], r['sd_cm']), textcoords='offset points', xytext=(6, 4))
    xx = np.linspace(0.8, 4, 50)
    ax[1].plot(xx, a * xx ** p, '-', color='#257de0', alpha=.6, label=f'σ_w(d) = {a:.2f}·d^{p:.2f}')
    ax[1].set_xlabel('base-to-wall distance d (m)'); ax[1].set_ylabel('per-sweep width SD (cm)'); ax[1].grid(alpha=.3); ax[1].legend(fontsize=8)
    ax[1].set_title('Width noise vs distance (2 points: exact fit)')
    fig.tight_layout(); fig.savefig(OUT / 'fig_sigma_range.png', dpi=130)
    for r in segs_out:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k not in ('planes', 'widths_cm')})
    print('scatter', scat); print('scatter fit', scatter_fit); print('sigma_w fit', sigma_fit, 'phi', phi, 'B', B)


if __name__ == '__main__':
    main()
