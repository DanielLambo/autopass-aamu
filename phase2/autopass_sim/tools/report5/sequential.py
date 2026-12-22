"""Report 5.1: is the anytime-valid PASS rule still valid when sweeps are correlated?

Rules (all test 'width > requirement + B' after every sweep; nominal alpha = Phi(-2) = 2.28 %):
  fixed      z = 2                                               Reports 2-3
  report4    two-sided normal mixture at 2*alpha, V / VIF        Report 4 default (shield one_sided=True)
  strict     two-sided normal mixture at alpha, V / VIF          shield one_sided=False
  robust     exact one-sided boundary with V divided by 95 % upper limits, taken from the recordings, for the long-run
             variance factor (static, blocks of 10 sweeps) and for walk noise relative to the static noise model
  exact      half-normal mixture (one-sided), V / VIF, plus the end correction phi/(1-phi) * (Y_n - Y_0)

PROVEN for `exact`: Gaussian AR(1) noise with known phi in [0, 1), any stopping time. Sketch, X_t = phi X_{t-1} + e_t:
    sum_{1..n} X_t = sum e_t / (1 - phi)  -  phi/(1-phi) * (X_n - X_0),
  the first term is a Gaussian martingale whose variance is n sigma^2 (1+phi)/(1-phi), i.e. exactly the VIF, and
  X_n - X_0 = Y_n - Y_0 is observable because the unknown mean cancels. Mixing exp(lam S - lam^2 V/2) over lam ~ |N(0, 1/rho)|
  gives M = 2 sqrt(rho/(V+rho)) exp(S^2 / (2(V+rho))) Phi(S / sqrt(V+rho)), a supermartingale for every mean <= 0; Ville.
SIMULATED ONLY: everything else (report4 under AR(1), wrong phi, slow drift, heavy tails, wrong sigma, resampled real residuals).
-> results/report5/uncertainty/sequential.json"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats, special

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
from autopass_sim.shield import rho_from_tuning, alpha_from_z, z_threshold, variance_inflation   # noqa: E402
OUT = ROOT / 'results/report5/uncertainty'; R4 = ROOT / 'results/report4'
ALPHA = alpha_from_z(2.0); TR, N = 20000, 400; LOOKS = (1, 5, 20, 80, 400)


ROB = dict(vif=1.0, sd2=1.0)     # filled in main() from the recordings


def exact_boundary(v, alpha, rho):
    """Smallest s with 2 sqrt(rho/(v+rho)) exp(s^2/2(v+rho)) Phi(s/sqrt(v+rho)) >= 1/alpha  (one-sided, exact Ville bound)."""
    v = np.asarray(v, float); c = np.log(1 / alpha) - np.log(2) + 0.5 * np.log((v + rho) / rho); x = np.sqrt(2 * np.maximum(c, 1e-9)) + 0.1
    for _ in range(60):
        f = x * x / 2 + special.log_ndtr(x) - c; x = x - f / (x + np.exp(-x * x / 2 - special.log_ndtr(x)) / math.sqrt(2 * math.pi))
    return x * np.sqrt(v + rho)


def z_exact(V, alpha, n_tune=5.0, sigma_ref=2.0):
    return exact_boundary(V, alpha, rho_from_tuning(n_tune, sigma_ref, 2 * alpha)) / np.sqrt(V)


def ever(X, phi, sigma, rules=('fixed', 'report4', 'strict', 'exact', 'robust'), infl=None):
    """X: (trials, N+1) noise in cm at the worst-case null; column 0 is the first sweep. -> P(ever PASS by look k)."""
    vif = variance_inflation(phi); n = np.arange(1, X.shape[1] + 1); V = n / sigma ** 2 / vif
    S = X.cumsum(1); out = {}
    rho2, rho1 = rho_from_tuning(5, 2, 2 * ALPHA), rho_from_tuning(5, 2, ALPHA)
    mean = S / n
    zt = {'fixed': 2.0, 'report4': np.sqrt((V + rho2) * np.log((V + rho2) / (rho2 * (2 * ALPHA) ** 2)) / V),
          'strict': np.sqrt((V + rho1) * np.log((V + rho1) / (rho1 * ALPHA ** 2)) / V)}
    for r in rules:
        if r == 'robust':                                    # exact boundary, information divided by upper confidence limits of the data
            Vr = V * vif / ROB['vif'] / (infl or ROB['sd2']); hit = mean >= exact_boundary(Vr, ALPHA, rho2) / Vr
        elif r == 'exact':                                     # sweep 0 anchors the end correction; evidence is sweeps 1..n
            m = n[1:] - 1; s = (S[:, 1:] - X[:, :1]) + phi / (1 - phi) * (X[:, 1:] - X[:, :1]); v = m * sigma ** 2 * vif
            hit = s / (sigma ** 2 * vif) >= exact_boundary(m / sigma ** 2 / vif, ALPHA, rho2)
            hit = np.c_[np.zeros(len(X), bool), hit]
        else:
            hit = mean >= zt[r] / np.sqrt(V)
        c = np.maximum.accumulate(hit, 1).mean(0); out[r] = {str(k): float(c[min(k, X.shape[1]) - 1]) for k in LOOKS}
    return out


def ar1(rng, phi, n=N, tr=TR, e=None):
    e = rng.standard_normal((tr, n)) if e is None else e
    X = np.empty_like(e); X[:, 0] = e[:, 0]; s = math.sqrt(1 - phi * phi)
    for t in range(1, n): X[:, t] = phi * X[:, t - 1] + s * e[:, t]
    return X


def main():
    p1, p2 = json.load(open(R4 / 'p1.json')), json.load(open(R4 / 'p2.json')); a, p, PHI = p1['sigma_w_fit']['a'], p1['sigma_w_fit']['p'], p1['phi']
    sig = lambda d: a * np.asarray(d) ** p; res = {}
    gapv = [v for v in p2['visits'] if v['mode'] == 'gap']
    def sd2(vs):                                             # pooled (walk variance / static-model variance), 95 % upper limit
        nu = sum(len(v['widths_cm']) - 1 for v in vs); q = sum((len(v['widths_cm']) - 1) * np.var(v['widths_cm'], ddof=1) / float(sig(v['d_m'])) ** 2 for v in vs)
        return q / nu, q / stats.chi2.ppf(.05, nu)
    num = nu = 0
    for s in p1['segments']:
        w = np.array(s['widths_cm'], float); w = w[np.isfinite(w)]; K = len(w) // 10; num += (K - 1) * 10 * w[:K * 10].reshape(K, 10).mean(1).var(ddof=1) / w.var(ddof=1); nu += K - 1
    ROB.update(vif=float(max(num / stats.chi2.ppf(.05, nu), 1)), sd2=float(max(sd2(gapv)[1], 1))); print('robust', ROB, 'point', num / nu, sd2(gapv)[0])
    S0 = 2.0; rng = np.random.default_rng(0); A = {}
    for ph in (0.0, PHI, 0.3, 0.6, 0.9): A[f'AR(1) phi={ph:.2f}, phi known'] = ever(ar1(rng, ph) * S0, ph, S0)
    A['AR(1) phi=0.30, rule told 0.07'] = ever(ar1(rng, 0.3) * S0, PHI, S0)
    A['AR(1) phi=0.07, rule told 0.30'] = ever(ar1(rng, PHI) * S0, 0.3, S0)
    slow = math.sqrt(1 - .07) * rng.standard_normal((TR, N)) + math.sqrt(.07) * ar1(rng, 0.98)
    A['7% slow drift (lag-1 = 0.07)'] = ever(slow * S0, PHI, S0)
    for rc in (0.05, 0.2): A[f'shared visit error, {int(rc*100)}% of variance'] = ever((math.sqrt(1 - rc) * rng.standard_normal((TR, N)) + math.sqrt(rc) * rng.standard_normal((TR, 1))) * S0, PHI, S0)
    A['heavy tails (t, 4 df)'] = ever(rng.standard_t(4, (TR, N)) / math.sqrt(2) * S0, 0.0, S0)
    A['noise 1.5x the model'] = ever(1.5 * S0 * rng.standard_normal((TR, N)), 0.0, S0)

    # ---------------------------------------------------------- what the real sweeps look like
    seqs = [('static ' + s['label'], (lambda x: x[np.isfinite(x)])(np.array(s['widths_cm'], float)), s['d_m'], True) for s in p1['segments']]
    seqs += [(f"{v['feature']} {v['walk']}", np.array(v['widths_cm']), v['d_m'], False) for v in p2['visits'] if v['mode'] == 'gap']
    diag = []
    for name, w, d, st in seqs:
        r = w - w.mean(); n = len(r); ac = [float((r[:-k] * r[k:]).sum() / (r * r).sum()) for k in range(1, min(11, n // 3))]
        lb = n * (n + 2) * sum(c * c / (n - k - 1) for k, c in enumerate(ac)); row = dict(name=name, n=n, acf=ac, ljung_box_p=float(stats.chi2.sf(lb, len(ac))), ks_p=float(stats.kstest(r / r.std(ddof=1), 'norm').pvalue), ex_kurt=float(stats.kurtosis(r)))
        bv = {}
        for m in (2, 5, 10, 15):
            K = n // m
            if K >= 7:
                q = m * r[:K * m].reshape(K, m).mean(1).var(ddof=1) / r.var(ddof=1); bv[m] = dict(ratio=float(q), lo=float(q * (K - 1) / stats.chi2.ppf(.95, K - 1)), hi=float(q * (K - 1) / stats.chi2.ppf(.05, K - 1)), blocks=K)
        row['block'] = bv; diag.append(row)

    # ---------------------------------------------------------- resampled REAL residuals (blocks of 10 sweeps), scaled by the static noise model
    def boot(group):
        X = np.empty((TR, N)); src = [((w - w.mean()) * math.sqrt(len(w) / (len(w) - 1)) / float(sig(d)) * S0) for _, w, d, st in group]; ps = np.array([max(len(s) - 9, 1) for s in src], float); ps /= ps.sum()
        for b in range(0, N, 10):
            k = rng.choice(len(src), TR, p=ps)
            for i, s in enumerate(src):
                m = np.flatnonzero(k == i); st = rng.integers(0, max(len(s) - 9, 1), len(m)); X[m[:, None], np.arange(b, b + 10)] = s[st[:, None] + np.arange(10)] * rng.choice([-1, 1], (len(m), 1))
        return X
    A['real static residuals (257 sweeps)'] = ever(boot([s for s in seqs if s[3]]), PHI, S0)
    A['real walk residuals (174 sweeps)'] = ever(boot([s for s in seqs if not s[3]]), PHI, S0)
    for f in ('F01', 'F03', 'F04'):                          # noise factor from the OTHER two openings
        A[f'real walk residuals, {f} left out'] = ever(boot([s for s in seqs if s[0].startswith(f)]), PHI, S0, infl=max(1.0, sd2([v for v in gapv if v['feature'] != f])[1]))
    nst, nwk = sum(len(s[1]) for s in seqs if s[3]), sum(len(s[1]) for s in seqs if not s[3]); assert (nst, nwk) == (257, 174), (nst, nwk)

    # ---------------------------------------------------------- what the exact rule costs (half-width multiplier)
    cost = [{'n': n, 'sigma': S0, **{k: float(f(n / S0 ** 2)) for k, f in (('report4', lambda V: z_threshold(V, 'mixture', alpha=ALPHA)), ('exact', lambda V: z_exact(V, ALPHA)), ('strict', lambda V: z_threshold(V, 'mixture', alpha=ALPHA, one_sided=False)))}} for n in (5, 20, 80, 400)]
    # ---------------------------------------------------------- bias outside the bound: error that no rule on sweeps can remove
    tau = json.load(open(OUT / 'error_sources.json'))['components']; ts = math.hypot(tau['between_opening_sd_cm'], tau['between_visit_sd_cm'])
    tail = {f'{B:.1f}': float(stats.norm.sf(B / ts)) for B in (5.26, 7.4, 10, 12.5, 15)}
    # sweeps can only shrink the noise part: half-width for one visit vs number of openings used to set B
    json.dump(dict(alpha=ALPHA, trials=TR, max_looks=N, audit=A, diagnostics=diag, cost_z=cost, bias_sd_total_cm=ts, one_sided_bias_tail=tail, robust=dict(ROB, vif_point=float(num / nu), sd2_point=float(sd2(gapv)[0])),
                   source='audit rows named "real" resample saved Report 4 per-sweep widths; all others are simulated'), open(OUT / 'sequential.json', 'w'), indent=1)
    print(f"{'worst-case wrong PASS % by look 1/5/20/80/400':45}")
    for k, v in A.items(): print(f'{k:42}', *[f"{r}: " + '/'.join(f'{100 * x:.2f}' for x in v[r].values()) for r in v], sep='  ')
    for r in diag: print(r['name'], r['n'], [round(x, 2) for x in r['acf'][:6]], 'LB p', round(r['ljung_box_p'], 3), 'KS p', round(r['ks_p'], 3), 'kurt', round(r['ex_kurt'], 2), {m: [round(b[q], 2) for q in ('ratio', 'lo', 'hi')] for m, b in r['block'].items()})
    print(cost); print('bias sd', ts, tail)


if __name__ == '__main__': main()
