"""Agent-specific routes from one agent-independent map: the Report 5 route experiments (all simulated).

select   wrong-route rate when the planner chooses the route from the measured map, worst case: every candidate
         opening is exactly at the requirement and reads wide by the full bias bound, checked after every sweep.
static   one survey, five agents: certified routes against a point-estimate map, a frozen ADA pass/fail map and
         the per-route error split; also with real biases larger than the stored bound.
travel   adaptive travel over FLAG openings: certified only, optimistic, expected time.
checks   which openings to measure by hand next: chosen for the routes, by closeness to a threshold, or at random.

python tools/report5/route_eval.py select|static|travel|checks [--procs 2]
Confidence intervals resample whole floors.
"""
import argparse, json, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1")
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from autopass_sim.atlas import (PROFILES, RouteAtlas, RouteGraph, bounds, lower_bound, make_floor,  # noqa: E402
                                p_passable, route_split, survey, travel)
from autopass_sim.shield import z_threshold, variance_inflation                          # noqa: E402
from rl_configs import NOISE                                                             # noqa: E402

OUT = "results/report5/routes"
ALPHA = 0.05
ADA = 81.3


def ci(df, col, by="floor", n=2000, seed=0):
    """Mean and 95% interval of a ratio of sums, resampling floors. col: (numerator, denominator) columns."""
    g = df.groupby(by)[list(col)].sum().to_numpy(float)
    k = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    b = g[k].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        r = b[:, 0] / b[:, 1]
    t = g.sum(0)
    return dict(value=float(t[0] / t[1]) if t[1] else None, ci=[float(v) for v in np.nanpercentile(r, [2.5, 97.5])], n=int(t[1]))


# -------------------------------------------------------------------------------------------------- select
def select(a):
    trials, looks, rows = 20000, 40, []
    s, phi = NOISE["a"] * 1.2 ** NOISE["p"], NOISE["phi"]
    V = np.arange(1, looks + 1) / s ** 2 / variance_inflation(phi)
    zt = lambda al: np.array([z_threshold(v, "mixture", alpha=al) for v in V])
    for topo in ("hall", "rooms"):
        for N in (1, 2, 4, 8, 16):
            rng = np.random.default_rng(N)
            # hall: N parallel openings between two halls. rooms: two columns of N rooms joined by N openings, with
            # wide openings along each column; the trip starts and ends in the middle row.
            n_k = np.ones(N, int) if topo == "hall" else 1 + 2 * np.abs(np.arange(N) - N // 2)
            M = N if topo == "hall" else N + 2 * (N - 1)
            wrong = dict.fromkeys(("per opening", "split over route", "split over map"), 0)
            Z1, Zn, ZM = zt(ALPHA), np.array([zt(ALPHA / n) for n in n_k]), zt(ALPHA / M)
            for _ in range(trials // 2000):
                e = rng.standard_normal((2000, N, looks))
                for k in range(1, looks):
                    e[:, :, k] = phi * e[:, :, k - 1] + math.sqrt(1 - phi ** 2) * e[:, :, k]
                T = s * np.cumsum(e, 2) / np.arange(1, looks + 1) * np.sqrt(V)       # (w_hat - B - w_A) / SE
                for m, Z in (("per opening", Z1), ("split over route", Zn), ("split over map", ZM)):
                    wrong[m] += int((T >= Z).any((1, 2)).sum())
            for m, c in wrong.items():
                p = c / trials
                rows.append(dict(topology=topo, N=N, M=M, method=m, wrong=p, se=math.sqrt(p * (1 - p) / trials), trials=trials))
    df = pd.DataFrame(rows)
    print(df.pivot_table(index=["topology", "N"], columns="method", values="wrong").round(4).to_string())
    return dict(alpha=ALPHA, looks=looks, rows=rows)


# -------------------------------------------------------------------------------------------------- static
def _floor(seed, bias_scale=1.0):
    rng = np.random.default_rng(seed)
    f = make_floor(rng)
    return f, survey(f, rng, NOISE, bias_scale=bias_scale), rng


def static_job(a):
    seed, scale, n_od = a
    f, m, rng = _floor(seed, scale)
    out, L = [], bounds(m, ALPHA)[0]
    L1 = np.array([lower_bound(e, ALPHA) for e in m]); w_hat = np.array([e.width_cm for e in m])
    for od in range(n_od):
        s, t = f.random_point(rng), f.random_point(rng)
        while t[1] == s[1]:
            t = f.random_point(rng)
        g = RouteGraph(m, s, t)
        at = RouteAtlas(g, ALPHA)
        for pr in PROFILES:
            wA = pr.width_cm
            best = g.shortest(f.w >= wA)[0]
            R = {"point estimate": g.shortest(w_hat >= wA), "frozen ADA map": g.shortest(L >= ADA),
                 "per opening": g.shortest(L1 >= wA), "split over route": route_split(g, wA, ALPHA),
                 "split over map": at.query(wA)}
            for k, (d, used) in R.items():
                ans = used is not None
                bad = ans and any(f.w[i] < wA for i in used)
                good = ans and not bad
                out.append(dict(floor=seed, scale=scale, od=od, agent=pr.name, method=k, one=1, feasible=int(np.isfinite(best)),
                                answered=int(ans), wrong=int(bad), good=int(good and np.isfinite(best)),
                                length=d if good else 0.0, best=best if good else 0.0, n_routes=len(at.steps)))
    return out


def static(a):
    jobs = [(s, 1.0, 5) for s in range(1000, 1000 + a.floors)] + [(s, k, 5) for k in (1.5, 2.0) for s in range(1000, 1000 + a.floors)]
    with Pool(a.procs) as p:
        D = pd.DataFrame([r for x in p.imap_unordered(static_job, jobs, chunksize=4) for r in x])
    rows = []
    for (sc, m), g in D.groupby(["scale", "method"]):
        for ag, h in [("all", g)] + list(g.groupby("agent")):
            rows.append(dict(bias_scale=sc, method=m, agent=ag, wrong=ci(h, ("wrong", "answered")), answered=ci(h, ("good", "feasible")),
                             detour=ci(h, ("length", "best"))))
    q = D[(D.scale == 1) & (D.method == "split over map") & (D.agent == "Walker")].n_routes
    f, m, rng = _floor(1000); g = RouteGraph(m, f.random_point(rng), f.random_point(rng)); at = RouteAtlas(g, ALPHA)
    n = 2000; W = np.linspace(50, 150, n)
    t0 = time.perf_counter(); [at.query(w) for w in W]; t1 = time.perf_counter()
    show = pd.DataFrame([dict(scale=r["bias_scale"], method=r["method"], agent=r["agent"], wrong=r["wrong"]["value"], answered=r["answered"]["value"],
                              detour=r["detour"]["value"]) for r in rows])
    print(show[show.agent == "all"].round(4).to_string()); print(show[(show.scale == 1)].pivot_table(index="agent", columns="method", values=["wrong", "answered", "detour"]).round(3).T.to_string())
    return dict(alpha=ALPHA, floors=a.floors, trips_per_floor=5, rows=rows, atlas=dict(mean_routes=float(q.mean()), max_routes=int(q.max()), query_us=(t1 - t0) / n * 1e6))


# -------------------------------------------------------------------------------------------------- travel
def travel_job(a):
    seed, n_od = a
    f, m, rng = _floor(seed); out = []; LU = bounds(m, ALPHA)
    for od in range(n_od):
        s, t = f.random_point(rng), f.random_point(rng)
        while t[1] == s[1]:
            t = f.random_point(rng)
        g = RouteGraph(m, s, t)
        for pr in PROFILES:
            best = g.shortest(f.w >= pr.width_cm)[0]
            ok = int(np.isfinite(best)); best = best if ok else 0.0      # trips with no passable route stay in
            for pol in ("certified", "optimistic", "expected"):
                r = travel(g, pr, f.w, pol, ALPHA, LU)
                out.append(dict(floor=seed, od=od, agent=pr.name, policy=pol, one=1, feasible=ok, arrived=int(r["arrived"]), dead=r["dead_ends"],
                                trip_dead=int(r["dead_ends"] > 0), time=r["time_s"], best=best / pr.speed,
                                total=r["time_s"] if r["arrived"] else r["time_s"] + 600.0,
                                t_arr=r["time_s"] if r["arrived"] else 0.0, b_arr=best / pr.speed if r["arrived"] else 0.0))
    return out


def travel_exp(a):
    with Pool(a.procs) as p:
        D = pd.DataFrame([r for x in p.imap_unordered(travel_job, [(s, 4) for s in range(9000, 9000 + a.floors)], chunksize=2) for r in x])
    rows = []
    for m, g in D.groupby("policy"):
        for ag, h in [("all", g)] + list(g.groupby("agent")):
            rows.append(dict(policy=m, agent=ag, arrived=ci(h, ("arrived", "feasible")), dead_ends=ci(h, ("dead", "one")), trips_with_dead_end=ci(h, ("trip_dead", "one")),
                             time_ratio=ci(h, ("t_arr", "b_arr")), cost_s=ci(h, ("total", "one"))))
    # calibration of P(passable) on every opening and agent of the same maps
    cal = []
    for s in range(9000, 9000 + a.floors):
        f, m, _ = _floor(s)
        cal += [(s, p_passable(e, pr.width_cm), f.w[e.id] >= pr.width_cm) for e in m for pr in PROFILES]
    C = pd.DataFrame(cal, columns=["floor", "p", "ok"]); C = C[(C.p > 0) & (C.p < 1)]
    C["bin"] = np.minimum((C.p * 5).astype(int), 4)
    calib = [dict(bin=int(b), n=len(g), predicted=float(g.p.mean()), observed=float(g.ok.mean())) for b, g in C.groupby("bin")]
    print(pd.DataFrame(calib).round(3).to_string())
    W = D.pivot_table(index=["floor", "od", "agent"], columns="policy", values=["total", "dead", "arrived"])
    P = pd.DataFrame(dict(d_cost=W["total"]["expected"] - W["total"]["optimistic"], d_dead=W["dead"]["expected"] - W["dead"]["optimistic"],
                          d_cost_cert=W["total"]["expected"] - W["total"]["certified"], one=1)).reset_index()
    paired = {k: ci(P, (k, "one")) for k in ("d_cost", "d_dead", "d_cost_cert")}
    print(pd.DataFrame([dict(policy=r["policy"], agent=r["agent"], **{k: r[k]["value"] for k in ("arrived", "dead_ends", "trips_with_dead_end", "time_ratio", "cost_s")}) for r in rows]).round(3).to_string())
    print(json.dumps(paired))
    return dict(alpha=ALPHA, floors=a.floors, trips_per_floor=4, give_up_s=600, rows=rows, calibration=calib, paired_expected_minus=paired)


# -------------------------------------------------------------------------------------------------- checks
B_HAND = 0.5            # cm, error bound of a tape-measured width (assumed)


def _gain(f_xy, m, gs, L):
    """Route value of settling each FLAG opening: summed over trips and agents that lack their optimistic route,
    (time saved) x P(all FLAG openings on that route pass), shared among those openings."""
    v = np.zeros(len(m))
    U = bounds(m, ALPHA)[1]
    for g in gs:
        for pr in PROFILES:
            wA = pr.width_cm
            flag = (L < wA) & (U >= wA)
            d0 = min(g.shortest(L >= wA)[0] / pr.speed, 600.0)
            d1, used = g.shortest((L >= wA) | flag)
            if used is None:
                continue
            fl = [i for i in used if flag[i]]
            if fl and d1 / pr.speed < d0:
                v[fl] += (d0 - d1 / pr.speed) * np.prod([p_passable(m[i], wA) for i in fl]) / len(fl)
    return v


def checks_job(a):
    seed, k_max = a
    f, m0, rng = _floor(seed)
    def trips(n):
        out = []
        while len(out) < n:
            s, t = f.random_point(rng), f.random_point(rng)
            if s[1] != t[1]:
                out.append((s, t))
        return out
    plan, test = trips(12), trips(12)                      # choose on some trips, score on others
    order_rng = np.random.default_rng(seed + 10 ** 6); out = []
    W = np.array([p.width_cm for p in PROFILES])
    for how in ("route value", "closest to a threshold", "random"):
        m, done = list(m0), set()
        for k in range(k_max + 1):
            L = bounds(m, ALPHA)[0]
            c = n = 0
            for s, t in test:
                g = RouteGraph(m, s, t)
                for w in W:
                    if np.isfinite(g.shortest(f.w >= w)[0]):
                        n += 1; c += g.shortest(L >= w)[1] is not None
            out.append(dict(floor=seed, how=how, k=k, certified=c, n=n))
            left = [i for i in range(len(m)) if i not in done]
            if not left:
                break
            if how == "random":
                e = int(order_rng.choice(left))
            elif how == "closest to a threshold":
                e = min(left, key=lambda i: np.abs(m[i].width_cm - W).min())
            else:
                v = _gain(None, m, [RouteGraph(m, s, t) for s, t in plan], L)
                e = max(left, key=lambda i: v[i])
            done.add(e)
            m[e] = replace(m[e], width_cm=float(f.w[e] + rng.uniform(-B_HAND, B_HAND)), B=B_HAND, V=1e4)
    return out


def checks(a):
    with Pool(a.procs) as p:
        D = pd.DataFrame([r for x in p.imap_unordered(checks_job, [(s, 8) for s in range(6000, 6000 + a.floors)], chunksize=2) for r in x])
    rows = [dict(how=h, k=int(k), **ci(g, ("certified", "n"))) for (h, k), g in D.groupby(["how", "k"])]
    print(pd.DataFrame(rows).pivot_table(index="k", columns="how", values="value").round(3).to_string())
    return dict(alpha=ALPHA, floors=a.floors, trips_scored=12, hand_bound_cm=B_HAND, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["select", "static", "travel", "checks"])
    ap.add_argument("--procs", type=int, default=2); ap.add_argument("--floors", type=int, default=300)
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    r = dict(select=select, static=static, travel=travel_exp, checks=checks)[a.what](a)
    json.dump(dict(noise=NOISE, **r), open(f"{OUT}/{a.what}.json", "w"), indent=1)
