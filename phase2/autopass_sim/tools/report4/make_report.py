"""Figures + results/report4/summary.md + results.json from the step outputs."""
import csv, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/report4'; DATA = Path.home() / 'autopass/data/2026-12-17'
BLUE, GRAY, INK, INK2 = '#257de0', '#9c9c9c', '#191919', '#666666'
STATUS = {'PASS': '#0aac23', 'FLAG': '#fbb315', 'FAIL': '#dc3c3d'}
plt.rcParams.update({'axes.edgecolor': GRAY, 'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10})
J = lambda n: json.load(open(OUT / n))
cfg, p1, p2, p3, p4, mp, ramp = J('config.json'), J('p1.json'), J('p2.json'), J('p3.json'), J('p4.json'), J('map.json'), J('ramp.json')
s4 = pd.read_csv(OUT / 's4/summary.csv'); s4j = J('s4/s4.json')
manifest = list(csv.DictReader(open(DATA / 'manifest.csv')))
s1 = []
for f in sorted((OUT / 's1').glob('*/s1_false_pass.json')):
    s1 += json.load(open(f))['rows']
B = p1['B_cm']

# ---------------- fig: width error per feature
feats = [r['feature'] for r in p2['per_feature']]
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.axhspan(-B, B, color='#efefef', zorder=0)
ax.axhline(0, color=GRAY, lw=1)
ax.text(-0.45, B + 0.8, f'±B = ±{B:.1f} cm', va='bottom', ha='left', color=INK2, fontsize=8)
for i, f in enumerate(feats):
    vs = [v for v in p2['visits'] if v['feature'] == f]
    e = [v['error_cm'] for v in vs if v['detected']]
    ax.plot(np.full(len(e), i) + np.linspace(-0.12, 0.12, len(e)) if len(e) > 1 else [i] * len(e), e, 'o', ms=8,
            color=BLUE, markeredgecolor='white', markeredgewidth=1.5, zorder=3)
    nm = sum(not v['detected'] for v in vs)
    lab = f"{sum(v['detected'] for v in vs)}/{len(vs)} det."
    ax.text(i, -32, lab + (f"\n{nm} miss" if nm else ''), ha='center', va='top', fontsize=8, color=INK2)
ax.set_xticks(range(len(feats))); ax.set_xticklabels([f"{f}\n({r['mode']})" for f, r in zip(feats, p2['per_feature'])])
ax.set_ylim(-42, 100); ax.set_ylabel('width error vs tape (cm)'); ax.grid(axis='y', alpha=.25)
ax.set_title('Width error per visit (real Go2 data; frozen estimator; misses not plotted)', fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(OUT / 'fig_width_error.png', dpi=130); plt.close(fig)

# ---------------- fig: coverage
fig, ax = plt.subplots(figsize=(5, 3.6))
ks = ['68', '95']
ach = [p3[f'nominal_{k}']['coverage'] * 100 for k in ks]
ax.bar(range(2), ach, width=0.5, color=BLUE, zorder=2)
for i, k in enumerate(ks):
    ax.hlines(int(k), i - 0.35, i + 0.35, color=INK, lw=2, linestyles='--', zorder=3)
    ax.text(i + 0.37, int(k), f'nominal {k}%', va='center', fontsize=8, color=INK2)
    ax.text(i, ach[i] + 1.5, f'{ach[i]:.0f}%', ha='center', va='bottom', color=INK)
ax.set_xticks(range(2)); ax.set_xticklabels([f'{k}% interval\n(half-width {p3[f"nominal_{k}"]["mean_half_width_cm"]:.1f} cm)' for k in ks])
ax.set_xlim(-0.5, 1.9); ax.set_ylim(0, 105); ax.set_ylabel('intervals containing tape (%)')
ax.set_title(f'P3 coverage, n = {p3["nominal_68"]["n"]} detected visits', fontsize=10, color=INK); ax.grid(axis='y', alpha=.25)
fig.tight_layout(); fig.savefig(OUT / 'fig_coverage.png', dpi=130); plt.close(fig)

# ---------------- fig: profile grid
profs = list(cfg['p4']['profiles_cm'])
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for i, f in enumerate(feats):
    for j, pn in enumerate(profs):
        g = p4['grid'][f][pn]; v = g['verdict']
        wrong = v != 'FLAG' and v != g['truth']
        ax.add_patch(plt.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, color=STATUS[v], alpha=0.85))
        if wrong:
            ax.add_patch(plt.Rectangle((j + 0.08, i + 0.08), 0.84, 0.84, fill=False, ec=INK, lw=2.2, ls='--'))
        ax.text(j + 0.5, i + 0.42, v, ha='center', va='center', fontsize=9, color=INK, weight='bold')
        ax.text(j + 0.5, i + 0.72, ('WRONG, ' if wrong else '') + f"tape: {g['truth']}", ha='center', va='center', fontsize=7, color=INK)
ax.set_xlim(0, len(profs)); ax.set_ylim(len(feats), 0)
ax.set_xticks(np.arange(len(profs)) + 0.5); ax.set_xticklabels([f"{p.replace('_', ' ')}\n{cfg['p4']['profiles_cm'][p]} cm" for p in profs], fontsize=8)
ax.set_yticks(np.arange(len(feats)) + 0.5)
ax.set_yticklabels([f"{m['id']}  {m['width_cm']:.1f}±{m['SE_cm']:.1f}\n(tape {m['tape_cm']:.1f})" for m in mp], fontsize=8)
for s in ax.spines.values(): s.set_visible(False)
ax.tick_params(length=0)
ax.set_title(f"P4 map queries, mixture shield α = {p4['alpha']} (dashed outline = wrong vs tape)", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(OUT / 'fig_profile_grid.png', dpi=130); plt.close(fig)

# ---------------- summary.md
L = []
w = L.append
f1 = lambda x, d=1: '—' if x is None or (isinstance(x, float) and np.isnan(x)) else f'{x:.{d}f}'
w('# Report 4: real Go2 data, 2026-12-17 (branch `report4-seq`)\n')
w('Real LiDAR data from the Go2 (`/utlidar/cloud_deskewed`, odom frame, zero padding stripped), not simulated, except S1 and S4, '
  'which are simulations driven by the numbers measured here. The width estimator and every threshold were frozen on one development '
  'segment (static_F01, 2 m) and committed (`b28d6c8`) before any other segment or walk was scored. Tape was not used to choose any value.\n')
w('## Step −1 / 0: data\n')
w('| bag | duration (s) | deskewed msgs | odom msgs | size (GB) | status |'); w('|---|---|---|---|---|---|')
for r in manifest:
    w(f"| {r['bag']} | {r['duration_s']} | {r['cloud_deskewed']} | {r['robot_odom']} | {int(r['size_bytes'])/1e9:.2f} | {r['status']} |")
w('\n- Every bag was found as a loose `.db3` (renamed by Drive) or inside Drive zip parts -005/-007. No `metadata.yaml` or `.log` was downloaded, so each '
  '`metadata.yaml` is **reconstructed** from its db3. All bags open in rosbags, pass sqlite quick_check, and deserialise the first and last message of every topic.')
w('- `walk_C_earlier` is a second, distinct recording named `walk_C_0.db3` (10 min before walk_C), probably the renamed walk_C_interrupted. It is unused.')
w('- Not available: walk_C_interrupted (by that name), static_F02, .log files. Odom is one continuous frame across all bags (drift accumulates).\n')

w('## Step 1: estimator (frozen)\n')
w('- Sweep = 7 consecutive deskewed messages (~0.46 s). Heading frame from odom yaw; floor = z-mode below the base; height band 0.15–1.0 m.')
w('- **gap** (F01, F03, F04): RANSAC facing plane (2 cm, normal within 40° of heading). **Deviation from the spec:** the dev door has a stepped facing wall (left face ~35 cm in front of the right), '
  'so points are taken within **±40 cm** of the plane, not a few cm. Width = largest lateral gap overlapping ±0.8 m of the heading ray.')
w('- **corridor** (F02, F05a/b/c): sequential RANSAC lines within 30° of heading in a 0.3–3.5 m box; innermost line on each side; width = minimum perpendicular distance over the shared length. '
  'There was no corridor dev segment (static_F02 missing). Only code bugs found on synthetic walls were fixed.')
w('- Visit estimate = mean of per-sweep widths; detected if ≥ 50 % of sweeps return a width. Config: `results/report4/config.json`.\n')

w('## Step 2 / P1: static noise (static_F01)\n')
w('| segment | role | t (s) | d (m) | sweeps (det.) | mean (cm) | bias vs tape (cm) | SD σ (cm) | lag-1 φ |'); w('|---|---|---|---|---|---|---|---|---|')
for r in p1['segments']:
    w(f"| {r['label']} | {r['role']} | {r['t'][0]}–{r['t'][1]} | {r['d_m']:.2f} | {r['n_sweeps']} ({r['n_detected']}) | {r['mean_cm']:.1f} | {r['bias_cm']:+.1f} | {r['sd_cm']:.2f} | {r['phi']:.2f} |")
w(f"\nTape 85.7 cm. Only two still segments exist (1 m, 2 m). The bag ends while walking back, so there is no 3 m segment. The frozen still-segment rule (2D speed) starts the 2 m segment at 64.5 s, "
  "during the lie-down. On the dev window alone (70–131 s), SD = 2.27 cm.\n")
w('| range | wall-plane scatter std (cm) | robust MAD σ (cm) | Tuesday (cm) |'); w('|---|---|---|---|')
for s in p1['scatter_bins']:
    w(f"| {s['bin']} | {f1(s['std_cm'], 2)} | {f1(s['mad_sigma_cm'], 2)} | {s['tuesday_cm']} |")
sf, sw = p1['scatter_fit'], p1['sigma_w_fit']
w(f"\nPoint scatter is ~2 cm and flat with range (fit {sf['a']:.2f}·r^{sf['p']:.2f}). It does **not** reproduce Tuesday's 0.8 → 2.7 cm range trend. "
  f"Width noise model: **σ_w(d) = {sw['a']:.3f}·d^{sw['p']:.2f} cm** (two points, so the fit is exact). **φ = {p1['phi']:.3f}** (mean of the segments). "
  f"**B = {B:.2f} cm** = max |bias| over the static segments. This comes from **one feature (F01) only**, at two distances, one of which is the dev segment.\n")
w('![sigma vs range](fig_sigma_range.png)\n')

w('## Step 3 / P2: survey walks\n')
w('Stops: speed < 0.05 m/s for ≥ 2 s, grouped when within 0.5 m and 5 s (lie/stand transitions). Mapping confirmed by the operator (`mapping.json`). '
  'F01 was not visited in walk_C. F06 (ramp) stops are excluded from width stats. walk_F05b/F05c: each stop group is one pass (transits < 3 s dropped).\n')
w('| feature | geometry | walk | group | sweeps ok/total | detected | width (cm) | error (cm) | d (m) |'); w('|---|---|---|---|---|---|---|---|---|')
for v in p2['visits']:
    w(f"| {v['feature']} | {v['mode']} | {v['walk']} | G{v['group']} | {v['n_ok']}/{v['n_sweeps']} | {'yes' if v['detected'] else '**MISS**'} | "
      f"{f1(v.get('width_cm'))} | {(lambda e: '—' if e is None else f'{e:+.1f}')(v.get('error_cm'))} | {f1(v.get('d_m'), 2)} |")
w('\n| feature | tape (cm) | detection | mean width (cm) | error (cm) | SD across visits (cm) |'); w('|---|---|---|---|---|---|')
for r in p2['per_feature']:
    nv = f" (not visited: {', '.join(r['not_visited'])})" if r['not_visited'] else ''
    w(f"| {r['feature']} | {r['tape_cm']:.1f} | {r['detected']}/{r['visits']}{nv} | {f1(r.get('mean_width_cm'))} | {(lambda e: '—' if e is None else f'{e:+.1f}')(r.get('error_cm'))} | {f1(r.get('sd_across_visits_cm'))} |")
o = p2['overall']
w(f"\n**Overall (all {o['n_visits']} visits):** detection {o['n_detected']}/{o['n_visits']} ({o['detection_rate']*100:.0f} %), MAE **{o['MAE_cm']:.1f} cm**, signed bias **{o['bias_cm']:+.1f} cm**. "
  f"Laps A/B/C only ({o['laps_only']['n_visits']} visits): detection {o['laps_only']['n_detected']}/{o['laps_only']['n_visits']}, MAE {o['laps_only']['MAE_cm']:.1f} cm, bias {o['laps_only']['bias_cm']:+.1f} cm. "
  f"Mean |per-feature error| {o['per_feature_MAE_cm']:.1f} cm.\n")
gaps = [r for r in p2['per_feature'] if r['mode'] == 'gap']
gap_errs = ', '.join('%+.1f' % r['error_cm'] for r in gaps)
w(f"Gap mode (F01, F03, F04) detects every visit, with errors {gap_errs} cm. Corridor mode is the failure: "
  "F02 swings from −27 to +6 cm across walks. F05a is detected in 1 of 3 visits. Several F05b/F05c passes return 165–174 cm, where the estimator locks onto the room walls behind the panels. "
  "These are reported as measured. Nothing was hand-fixed.\n")
w('![width error](fig_width_error.png)\n')
w('**F06 ramp (bonus, post-hoc method, not frozen):**\n')
w('| walk | group | visible | slope (°) | rise (cm) | slope face (cm) |'); w('|---|---|---|---|---|---|')
for r in ramp['rows']:
    vis = 'yes' if r['visible'] and r['slope_deg'] >= 8 else ('doubtful' if r['visible'] else 'no')
    w(f"| {r['walk']} | G{r['group']} | {vis} | {f1(r.get('slope_deg'))} | {f1(r.get('rise_cm'))} | {f1(r.get('slope_face_len_cm'))} |")
w(f"\nExpected: rise 8.9 cm, slope face 30.5 cm, ≈ 17°. The ramp is visible in walks B and C (13–14°, rise 10–11 cm, face 35–40 cm). In walk A the best tilted plane is only 4°, which is not distinguishable from floor or clutter.\n")

w('## Step 4 / P3: calibration coverage (walks as held-out test)\n')
w(f"Interval = visit estimate ± (z·SE + B), SE = σ_w(d)/√n · √((1+φ)/(1−φ)) (inflation factor {p3['vif']:.3f}), B = {B:.2f} cm. σ, φ and B come from static data only.\n")
w('| nominal | coverage | n | mean half-width (cm) | B needed for nominal (cm) | σ factor needed (B fixed) |'); w('|---|---|---|---|---|---|')
for k in ['68', '95']:
    c = p3[f'nominal_{k}']
    w(f"| {k} % | **{c['coverage']*100:.0f} %** | {c['n']} | {c['mean_half_width_cm']:.1f} | {c['B_needed_cm']:.1f} | ×{c['sigma_factor_needed_with_B']:.0f} |")
w(f"\n**Coverage is far below nominal: {p3['nominal_68']['coverage']*100:.0f} % at both levels.** The intervals are about ±6 cm wide, and SE is small (many sweeps), so B does almost all the work. "
  f"Static-derived B ({B:.1f} cm) is much too small for the corridor features. Reaching 68 % would need B ≈ {p3['nominal_68']['B_needed_cm']:.0f} cm. "
  f"Reaching 95 % would need B ≈ {p3['nominal_95']['B_needed_cm']:.0f} cm, set by the gross corridor failures. The main result is unchanged.\n")
w('![coverage](fig_coverage.png)\n')

w('## Step 5 / P4: map and agent queries\n')
w('| id | type | width (cm) | SE (cm) | B (cm) | n sweeps | n walks/passes | tape (cm) |'); w('|---|---|---|---|---|---|---|---|')
for m in mp:
    w(f"| {m['id']} | {m['type']} | {m['width_cm']:.1f} | {m['SE_cm']:.2f} | {m['bias_bound_cm']:.1f} | {m['n_sweeps']} | {m['n_visits']} | {m['tape_cm']:.1f} |")
w(f"\nQueries: `survey.survey_feature` / `survey.query`, mixture shield, α = {p4['alpha']}, φ = {p1['phi']:.3f}.\n")
w('| feature | ' + ' | '.join(f"{p} ({cfg['p4']['profiles_cm'][p]})" for p in profs) + ' |'); w('|---|' + '---|' * len(profs))
for f in feats:
    cells = []
    for p in profs:
        g = p4['grid'][f][p]
        cells.append(g['verdict'] + (' ✗' if g['verdict'] not in ('FLAG', g['truth']) else ''))
    w(f'| {f} | ' + ' | '.join(cells) + ' |')
c = p4['counts']
w(f"\n✗ = wrong vs tape. **Wrong PASS {c['wrong_PASS']}, wrong FAIL {c['wrong_FAIL']}, FLAG {c['FLAG']}** (correct PASS {c['correct_PASS']}, correct FAIL {c['correct_FAIL']}) of {len(feats)*len(profs)} queries. "
  "Every wrong PASS is on a corridor feature (F05a/b/c) whose estimate is off by far more than B.\n")
w(f"**Route F01 → F02 → F04 → F05a**, route_alpha = α/4 = {p4['route_alpha']}:\n")
w('| profile | F01 | F02 | F04 | F05a | route verdict | tape truth |'); w('|---|---|---|---|---|---|---|')
for p, r in p4['route_query'].items():
    pf = r['per_feature']
    wrong = ' ✗' if r['verdict'] not in ('FLAG', r['truth']) else ''
    w(f"| {p} | {pf['F01']} | {pf['F02']} | {pf['F04']} | {pf['F05a']} | **{r['verdict']}**{wrong} | {r['truth']} |")
w('\nThe walker route PASS is wrong: F05a (65.5 cm) is narrower than the walker (66.0 cm), but the single detected F05a estimate was 88.9 cm.\n')
w('![profile grid](fig_profile_grid.png)\n')

w('## Step 6 / S1: worst-case false-PASS audit (simulated, 20,000 trials)\n')
w("`tools/s1_false_pass.py`, worst-case null at d = 2 m (simulator's σ and bias at their bound), Bonferroni K = 20.\n")
looks = [1, 5, 20, 80]
w('| shield | φ | ' + ' | '.join(f'{n} checks' for n in looks) + ' |'); w('|---|---|' + '---|' * len(looks))
for mode in ['fixed', 'bonferroni', 'mixture']:
    for phi in sorted({r['phi'] for r in s1}):
        rr = {r['n_max']: r['false_pass'] for r in s1 if r['mode'] == mode and r['phi'] == phi}
        tag = ' (measured)' if abs(phi - p1['phi']) < 1e-3 else ''
        w(f"| {mode} | {phi:g}{tag} | " + ' | '.join(f'{rr[n]*100:.2f} %' for n in looks) + ' |')
w(f"\nNominal α = Φ(−2) = 2.28 %. At the measured φ = {p1['phi']:.3f}, the fixed z = 2 rule reaches {[r for r in s1 if r['mode']=='fixed' and abs(r['phi']-p1['phi'])<1e-3 and r['n_max']==80][0]['false_pass']*100:.1f} % after 80 checks. "
  "Mixture and Bonferroni stay under α at every check count (Bonferroni is only guaranteed up to K = 20).\n")

w('## Step 7 / S4: Report 3 evaluation with measured σ, B, φ (simulated)\n')
w(f"600 fixed episodes (seeds 5000–5599) × 4 settings. Rule and v2-A zero-shot (3 seeds pooled, mask shield). "
  f"'measured' = per-sweep width w + β_door + σ_w(d)·AR(1)(φ), with β_door ~ U(−B, B), and the shield uses the same σ_w, B and φ "
  f"(σ_w = {s4j['measured']['a']:.3f}·d^{s4j['measured']['p']:.2f}, B = {s4j['measured']['B']:.2f}, φ = {s4j['measured']['phi']:.3f}). {s4j['n']} episodes, {s4j['runtime_s']:.0f} s.\n")
w('| setting | policy | shield | success before → measured | unsafe | FLAG before → measured | scans/door before → measured |'); w('|---|---|---|---|---|---|---|')
for (st, g, sh), d in s4.groupby(['setting', 'group', 'shield'], sort=False):
    b_, m_ = d[d.cond == 'before'].iloc[0], d[d.cond == 'measured'].iloc[0]
    w(f"| {st} | {g} | {sh} | {b_.success*100:.1f} → {m_.success*100:.1f} % | {b_.unsafe*100:.1f} → {m_.unsafe*100:.1f} % | "
      f"{b_.flag*100:.1f} → {m_.flag*100:.1f} % | {b_.scans_per_door:.1f} → {m_.scans_per_door:.1f} |")
w("\nUnsafe commits stay at 0, but **only because the simulated bias never leaves ±B**. The real walks above show errors well beyond the static B, so this 0 does not carry over to the real robot. "
  "With the measured B (5.3 cm vs the simulator's 0.5 cm), success drops by 11–15 points in main/uniform. The robot flags more and scans 1.5–2.3× more per door.\n")

w('## Caveats\n')
w('- B and φ come from one feature at two distances (no static_F02, no 3 m segment). σ_w(d) is an exact two-point fit.')
w('- Corridor mode had no development data. Its failures (F02 spread, F05 misses and outer-wall locks) dominate MAE, coverage and the wrong PASS count.')
w('- The gap slab is ±40 cm, not "a few cm" (stepped dev wall). The still-segment rule includes the lie-down at the start of the 2 m segment.')
w('- The stop-to-feature mapping was confirmed by the operator. The F06 ramp method is post hoc.')
(OUT / 'summary.md').write_text('\n'.join(L) + '\n')

# ---------------- results.json
res = dict(config=cfg, manifest=manifest, p1=p1, p2=p2, p3=p3, p4=p4, map=mp, ramp=ramp,
           s1=s1, s4=s4j, mapping=J('mapping.json'), stops=J('stop_groups.json'))
json.dump(res, open(OUT / 'results.json', 'w'), indent=1, default=float)
print('\n'.join(L))
