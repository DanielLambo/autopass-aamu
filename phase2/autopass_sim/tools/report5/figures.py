"""Report 5.1 figures for the corridor / uncertainty section. Reads results/report5/uncertainty/*.json only."""
import json, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = Path(__file__).resolve().parents[2] / 'results/report5/uncertainty'
try: apply_figure_style
except NameError:
    apply_figure_style = lambda **k: plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'legend.frameon': False})
    panel_letter = lambda ax, s, **k: ax.text(-.16, 1.03, s, transform=ax.transAxes, weight='bold', fontsize=10); check_figure = lambda *a, **k: None
apply_figure_style(sizes=(9, 8, 7))
E, S, T = (json.load(open(OUT / f)) for f in ('error_sources.json', 'sequential.json', 'synthetic_test2.json'))
BLUE, RED, GREY = '#1F5FA8', '#C0452B', '#6B6B6B'
NAME = dict(F01='Lab door', F03='Block-wall opening', F04='Cage gate', F02='Cabinet gap', F05a='Panels 65.5 cm', F05b='Panels 78.5 cm', F05c='Panels 84.5 cm')

# Shows: Where the width error comes from: error of each visit by opening, and the size of each error source for the three trusted openings.
# Methods:
# 1. Per-visit width error against tape from the saved Report 4 sweeps, 18 detected walk visits.
# 2. An opening is flagged when sweeps scatter by over 5 cm, visits disagree by over 10 cm, or under half the visits were detected.
# 3. Error sources from a random-effects fit (REML) to 10 visits of three openings; bars are 95% profile-likelihood intervals.
fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=.75))
order = ['F05c', 'F05b', 'F05a', 'F02', 'F04', 'F03', 'F01']; rng = np.random.default_rng(0)
for i, f in enumerate(order):
    e = [v['err'] for v in E['visits'] if v['feature'] == f and not v['static']]; ok = E['gates'][f]['trusted']
    a.scatter(e, i + rng.uniform(-.13, .13, len(e)), s=26, marker='o' if ok else 'x', color=BLUE if ok else RED, zorder=3, label=None)
a.axvspan(-5, 5, color='#E6E6E6', zorder=0); a.axvline(0, color=GREY, lw=.7); a.set_yticks(range(7), [NAME[f] for f in order]); a.set_xlabel('Width error against tape (cm)'); a.set_xlim(-38, 105)
a.scatter([], [], marker='o', color=BLUE, label='passes the self-checks'); a.scatter([], [], marker='x', color=RED, label='flagged by the self-checks'); a.legend(loc='upper right', fontsize=7, handletextpad=.2, borderaxespad=0)
a.set_title('Every large error is on a flagged opening'); panel_letter(a, 'a', dx=-.42)
c = E['components']; lab = ['Between openings\n(bias)', 'Between visits', 'Averaged\nsweep noise']; val = [c['between_opening_sd_cm'], c['between_visit_sd_cm'], c['se_of_visit_mean_median_cm']]; ci = [c['between_opening_ci95'], c['between_visit_ci95'], None]
for i, (v, q) in enumerate(zip(val, ci)):
    y = 2 - i
    if q: b.plot(q, [y, y], color=BLUE, lw=1.4)
    b.plot(v, y, 'o', color=BLUE, ms=6); b.annotate(f'{v:.1f}', (v, y), xytext=(0, 7), textcoords='offset points', ha='center', fontsize=8)
b.set_xscale('log'); b.set_xticks([.3, 1, 3, 10, 30], ['0.3', '1', '3', '10', '30']); b.minorticks_off(); b.set_xlim(.25, 40); b.set_ylim(-.6, 2.7); b.set_yticks([2, 1, 0], lab); b.set_xlabel('Standard deviation (cm)'); b.set_title('For trusted openings, bias dominates'); panel_letter(b, 'b', dx=-.5)
fig.savefig(OUT / 'fig_error_sources.png', dpi=300); check_figure(fig, str(OUT / 'fig_error_sources.png'), final_width_in=7.2, min_pt=7); plt.close(fig)

# Shows: Wrong-PASS rate against number of looks for three decision rules, in four noise situations. Dashed line is the 2.28% target.
# Methods:
# 1. 20,000 trials per case at the worst case: true width exactly at the requirement plus the bias bound.
# 2. The block-wall panel resamples real walk residuals in blocks of 10 sweeps; the other three panels are simulated noise.
# 3. Rates are the share of trials that ever returned PASS by that look.
P = [('AR(1) phi=0.30, phi known', 'Correlated sweeps,\ncorrelation known'), ('real walk residuals, F03 left out', 'Real walk noise,\nblock-wall opening'), ('7% slow drift (lag-1 = 0.07)', 'Slow drift hidden\nin 7% of the noise'), ('shared visit error, 20% of variance', 'Error shared by a visit,\n20% of the noise')]
fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True, gridspec_kw=dict(wspace=.12)); L = [1, 5, 20, 80, 400]
for i, (k, t) in enumerate(P):
    for r, col, m, ls, nm in (('fixed', GREY, 's', ':', 'Fixed z = 2 (Reports 2, 3)'), ('report4', RED, '^', '--', 'Report 4 rule'), ('robust', BLUE, 'o', '-', 'Report 5.1 rule')):
        ax[i].plot(L, [100 * S['audit'][k][r][str(x)] for x in L], ls, marker=m, ms=4, color=col, lw=1.4, label=nm, clip_on=False)
    ax[i].axhline(2.28, color='k', lw=.8, ls=(0, (6, 3))); ax[i].set_xscale('log'); ax[i].set_xticks(L, ['1', '5', '20', '80', '400']); ax[i].minorticks_off(); ax[i].set_title(t, fontsize=8); ax[i].set_xlim(.8, 520)
ax[0].set_ylim(-1.5, 54); ax[0].set_ylabel('Wrong PASS (%)'); fig.supxlabel('Number of sweeps checked', fontsize=9, y=-.06); h, l = ax[0].get_legend_handles_labels(); fig.legend(h, l, loc='upper center', bbox_to_anchor=(.5, 1.17), ncol=3, fontsize=8); ax[0].text(.95, 44, 'dashed line:\n2.28% target', fontsize=7)
fig.savefig(OUT / 'fig_guarantee.png', dpi=300); check_figure(fig, str(OUT / 'fig_guarantee.png'), final_width_in=7.2, min_pt=7); plt.close(fig)

# Shows: Width error of the Report 4 and Report 5.1 corridor estimators on 300 synthetic corridors, by corridor type.
# Methods:
# 1. 300 made-up corridors (100 of each type) with known width, 2 cm range noise, not used while writing the code.
# 2. One marker is one corridor; corridors where the estimator returned nothing are counted at the right.
fig, ax = plt.subplots(figsize=(5.2, 2.6)); y = 0; tk = []
for kind, nm in (('walls', 'Full-height'), ('cabinets', 'Cabinet gap'), ('panels', 'Low panels')):
    for v, col, m, vn in (('v2', BLUE, 'o', 'Report 5.1'), ('v1', RED, '^', 'Report 4')):
        g = [r for r in T['rows'] if r['kind'] == kind]; e = np.array([r[v] - r['true'] for r in g if r[v] is not None])
        ax.scatter(e, y + rng.uniform(-.25, .25, len(e)), s=9, marker=m, color=col, alpha=.55, lw=0); ax.text(236, y, f'{len(g) - len(e)}/{len(g)}', va='center', fontsize=7); tk.append((y, f'{nm}, {vn}')); y += 1
    y += .5
ax.set_yticks([t[0] for t in tk], [t[1] for t in tk]); ax.axvline(0, color=GREY, lw=.7, zorder=0); ax.set_xlim(-60, 230); ax.set_ylim(-.6, y - .3); ax.set_xlabel('Width error (cm), synthetic corridors'); ax.text(236, y - .35, 'missed', fontsize=7)
fig.savefig(OUT / 'fig_synthetic.png', dpi=300); check_figure(fig, str(OUT / 'fig_synthetic.png'), final_width_in=5.9, min_pt=7); plt.close(fig)
