"""Report 5 route and RL figures, drawn from results/report5/*. python tools/report5/figures.py [names...]"""
import json, os, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from autopass_sim.atlas import PROFILES, RouteAtlas, RouteGraph, bounds, make_floor, survey   # noqa: E402
from rl_configs import NOISE                                                                  # noqa: E402

R, OUT = os.path.join(ROOT, "results/report5"), os.path.join(ROOT, "results/report5/figures")
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 300,
                     "savefig.bbox": "tight"})
BLUE, ORANGE, TEAL, GREY, INK = "#1F5FA8", "#C2570C", "#0B7A6B", "#7A7A7A", "#222222"
CHECK = globals().get("CHECK")
load = lambda p: json.load(open(os.path.join(R, p)))


def save(fig, name):
    os.makedirs(OUT, exist_ok=True); p = os.path.join(OUT, name + ".png"); fig.savefig(p)
    if CHECK:
        CHECK(fig, p, final_width_in=7.2, min_pt=6.9)
    plt.close(fig)


def _draw_floor(ax, f):
    for j in range(len(f.ys) - 1):
        for i in range(len(f.xs)):
            y0, y1 = f.ys[j], f.ys[j + 1]
            gaps = sorted((p[1], w / 200) for p, w in zip(f.xy, f.w) if abs(p[0] - f.xs[i]) < 1e-9 and y0 < p[1] < y1)
            for y, h in gaps:
                ax.plot([f.xs[i]] * 2, [y0, y - h], color=INK, lw=1.3); y0 = y + h
            ax.plot([f.xs[i]] * 2, [y0, y1], color=INK, lw=1.3)
    for i in range(len(f.xs) - 1):
        for j in range(len(f.ys)):
            x0, x1 = f.xs[i], f.xs[i + 1]
            gaps = sorted((p[0], w / 200) for p, w in zip(f.xy, f.w) if abs(p[1] - f.ys[j]) < 1e-9 and x0 < p[0] < x1)
            for x, h in gaps:
                ax.plot([x0, x - h], [f.ys[j]] * 2, color=INK, lw=1.3); x0 = x + h
            ax.plot([x0, x1], [f.ys[j]] * 2, color=INK, lw=1.3)


def _pick():
    """First floor and trip (seeds from 1000) where at least four agents get a certified route and three of the routes differ."""
    for seed in range(1000, 3000):
        rng = np.random.default_rng(seed); f = make_floor(rng); m = survey(f, rng, NOISE)
        for _ in range(5):
            s, t = f.random_point(rng), f.random_point(rng)
            if s[1] == t[1]:
                continue
            g = RouteGraph(m, s, t); at = RouteAtlas(g, 0.05)
            q = {p.name: at.query(p.width_cm) for p in PROFILES}
            got = [tuple(v[1]) for v in q.values() if v[1] is not None]
            tops = [x[0] for x in at.steps]
            if len(got) >= 4 and len(set(got)) >= 3 and min(np.diff(tops), default=9) > 3:
                return seed, f, m, g, at, q
    raise RuntimeError("none found")


def atlas():
    # Shows: One simulated floor and trip, five agents. Left: floor plan with routes. Right: route length against required width.
    # Methods:
    # 1. One simulated floor, surveyed once with the Dec 17 noise model.
    # 2. One lower width bound per opening, 5% error split over all openings.
    # 3. Shortest route through openings whose bound clears each agent.
    # 4. First trip found where four agents have a certified route, three routes differ, and each serves a range over 3 cm.
    seed, f, m, g, at, q = _pick()
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), width_ratios=[1.35, 1], layout="constrained")
    _draw_floor(a, f)
    st = {"Walker": (BLUE, "-"), "Manual wheelchair": (TEAL, "--"), "ADA default": ("#8A6D00", ":"), "Power wheelchair": (ORANGE, "-."), "Hospital bed": ("#8E2C6B", (0, (6, 1.5)))}
    S, T = a_xy(g, f)
    groups = {}
    for p in PROFILES:
        if q[p.name][1] is not None:
            groups.setdefault(tuple(q[p.name][1]), []).append(p.name)
    for k, (used, names) in enumerate(groups.items()):
        pts = np.array([S] + [g.entries[i].xy for i in used] + [T]) + 0.16 * (k - (len(groups) - 1) / 2)
        c, ls = st[names[0]]
        a.plot(*pts.T, color=c, ls=ls, lw=2, label=" and ".join(names) + f", {q[names[0]][0]:.0f} m")
    a.plot(*S, "o", color=INK, ms=6); a.plot(*T, "s", color=INK, ms=6)
    a.annotate("start", S, xytext=(-8, 8), textcoords="offset points", fontsize=8); a.annotate("goal", T, xytext=(-9, -14), textcoords="offset points", fontsize=8)
    for n in (p.name for p in PROFILES if q[p.name][1] is None):
        a.plot([], [], color='none', label=f'{n}: no certified route')
    a.set_aspect("equal"); a.axis("off"); a.set_title("One survey, a different safe route for each agent")
    a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.0), ncols=2, handlelength=2.6)
    x = [50] + [s[0] for s in at.steps]; y = [s[1] for s in at.steps]
    for i, d in enumerate(y):
        b.plot([x[i], min(x[i + 1], 100)], [d, d], color=INK, lw=2.2)
    for p in (p for p in PROFILES if q[p.name][1] is not None):
        d = q[p.name][0]; b.plot([p.width_cm] * 2, [0, d], color=st[p.name][0], ls=st[p.name][1], lw=1.2); b.plot(p.width_cm, d, "o", color=st[p.name][0], ms=5)
    b.set(xlabel="Required clear width (cm)", ylabel="Shortest certified route (m)", ylim=(0, max(y) * 1.12), xlim=(55, 100))
    b.set_title("The stored answer for any width")
    save(fig, "fig_atlas"); print("floor seed", seed, {k: (round(v[0], 1), v[1]) for k, v in q.items()}, "steps", len(at.steps))


def a_xy(g, f):
    """Start and goal coordinates, recovered from the distance matrix rows by least squares on opening positions."""
    X = np.array([e.xy for e in g.entries]); out = []
    for n in (g.S, g.G):
        d = g.D[n, 0:2 * g.M:2]
        A = 2 * (X[1:] - X[0]); r = d[0] ** 2 - d[1:] ** 2 + (X[1:] ** 2).sum(1) - (X[0] ** 2).sum()
        out.append(np.linalg.lstsq(A, r, rcond=None)[0])
    return out


def select():
    # Shows: Wrong-route rate against number of candidate openings, two error splits, worst case. The route split passes the 5% limit; the map split stays under it.
    # Methods:
    # 1. Every candidate opening exactly at the requirement and read wide by the full bias bound.
    # 2. Checked after each of 40 sweeps; 20,000 simulated surveys per point.
    # 3. A route is wrong if any opening on it was certified.
    d = load("routes/select.json"); fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
    for m, c, mk, lab in (("split over route", ORANGE, "o", "split over the route"), ("split over map", BLUE, "s", "split over the map")):
        r = [x for x in d["rows"] if x["topology"] == "hall" and x["method"] == m]
        x, y = [v["N"] for v in r], [100 * v["wrong"] for v in r]
        ax.plot(x, y, color=c, marker=mk, lw=2, ms=5)
        ax.text(*((8.6, 14.5) if m == "split over route" else (15.5, y[-1] + 1.0)), lab, color=c, ha="right", fontsize=8)
    ax.axhline(5, color=GREY, ls="--", lw=1); ax.text(16.3, 5.5, "promised limit, 5%", color="#5A5A5A", ha="right", fontsize=8)
    ax.set(xlabel="Parallel openings to choose from", ylabel="Wrong certified routes (%)", xticks=[1, 2, 4, 8, 16], ylim=(0, 23)); ax.margins(x=0.05)
    ax.set_title("Choosing the route breaks the per-route promise"); save(fig, "fig_selection")


def travel():
    # Shows: Three travel policies. Bars of arrival, dead ends and trip time. Certified only: 57.5% arrive, none hit a dead end. Expected time: 98.3% arrive with 0.13 dead ends per trip against 0.33 for optimistic.
    # Methods:
    # 1. 300 simulated floors, four trips each, five agents, 6,000 trips per policy.
    # 2. An opening's true width is revealed when the agent reaches it.
    # 3. Arrival counted over trips that have a passable route; dead ends over all trips.
    # 4. Error bars: 95% intervals from resampling whole floors.
    d = {r["policy"]: r for r in load("routes/travel.json")["rows"] if r["agent"] == "all"}
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.5), layout="constrained", sharey=True)
    order = [("certified", "Certified only", GREY), ("optimistic", "Optimistic", ORANGE), ("expected", "Expected time (new)", BLUE)][::-1]
    for a, k, s, t, xl in ((ax[0], "arrived", 100, "Reaches the goal", "Trips with a passable route (%)"), (ax[1], "dead_ends", 1, "Dead ends", "Per trip"),
                           (ax[2], "time_ratio", 1, "Trip time", "Relative to the best possible")):
        for i, (p, lab, c) in enumerate(order):
            v = d[p][k]; a.barh(i, v["value"] * s, color=c, height=0.62)
            a.errorbar(v["value"] * s, i, xerr=[[(v["value"] - v["ci"][0]) * s], [(v["ci"][1] - v["value"]) * s]], color=INK, lw=1, capsize=2)
            a.text(v["ci"][1] * s + a_pad[k], i, f"{v['value'] * s:.0f}%" if s == 100 else f"{v['value']:.2f}", va="center", fontsize=8)
        a.set_title(t); a.set_xlabel(xl)
    ax[0].set_yticks(range(3), [o[1] for o in order], fontsize=9); ax[0].set_xlim(0, 118); ax[1].set_xlim(0, 0.42); ax[2].set_xlim(0, 1.5)
    save(fig, "fig_travel")


a_pad = {"arrived": 2, "dead_ends": 0.01, "time_ratio": 0.03}


def checks():
    # Shows: Share of trips with a certified route against openings measured by hand, three ways to choose them. After 8 checks route value reaches 82%, closest to a threshold 78%, random 69%.
    # Methods:
    # 1. 300 simulated floors; 12 trips to choose openings, 12 other trips to score.
    # 2. A hand check replaces the opening's width, error bound 0.5 cm.
    # 3. Shaded bands: 95% intervals from resampling whole floors.
    d = load("routes/checks.json")["rows"]; fig, ax = plt.subplots(figsize=(3.6, 2.7), layout="constrained")
    for h, c, mk, lab in (("route value", BLUE, "o", "chosen for the routes"), ("closest to a threshold", TEAL, "s", "closest to a threshold"), ("random", GREY, "^", "random")):
        r = [x for x in d if x["how"] == h]; k = np.array([x["k"] for x in r]); y = 100 * np.array([x["value"] for x in r]); q = 100 * np.array([x["ci"] for x in r])
        ax.fill_between(k, q[:, 0], q[:, 1], color=c, alpha=0.18, lw=0); ax.plot(k, y, color=c, marker=mk, ms=4, lw=2, label=lab)
    ax.set(xlabel="Openings measured by hand", ylabel="Trips with a certified route (%)", xticks=range(0, 9, 2), ylim=(55, 88)); ax.margins(x=0.05)
    ax.legend(loc="upper left"); ax.set_title("A few well-chosen checks go a long way"); save(fig, "fig_checks")


def diag():
    # Shows: Scans per door and viewpoint moves for the rule and the Report 3 policy, one part of the measured noise at a time. Only the bias bound changes either one much.
    # Methods:
    # 1. 600 paired episodes per condition; the Report 3 policy averaged over three training seeds.
    # 2. Each condition adds one measured noise part to the Report 3 sensor model.
    # 3. Error bars: 95% bootstrap intervals over episodes.
    d = load("rl/diag.json")["rows"]; fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    T = [("none", "Report 3\nsensor"), ("phi", "+ sweep\ncorrelation"), ("sigma", "+ range\nnoise"), ("bias", "+ bias\nbound"), ("all", "all three")]
    for a, k, t in ((ax[0], "scans_per_door", "Scans per door"), (ax[1], "gotos", "Viewpoint moves per episode")):
        for j, (p, c, lab, hatch) in enumerate((("rule", GREY, "Rule", None), ("v2-A", BLUE, "RL policy from Report 3", "///"))):
            r = [next(x for x in d if x["tag"] == tg and x["policy"] == p) for tg, _ in T]
            x = np.arange(5) + (j - 0.5) * 0.38; y = [v[k] for v in r]; e = np.abs(np.array([v[k + "_ci"] for v in r]).T - y)
            a.bar(x, y, 0.36, color=c, hatch=hatch, edgecolor="white", lw=0, label=lab); a.errorbar(x, y, yerr=e, fmt="none", color=INK, lw=1, capsize=2)
        a.set_xticks(range(5), [t_[1] for t_ in T]); a.set_ylabel(t)
    ax[0].legend(loc="upper left"); ax[0].set_title("The bias bound alone raises the scan count"); ax[1].set_title("The RL policy keeps moving to no effect"); save(fig, "fig_rl_why")


def final():
    # Shows: Success against scans per door for rules and RL policies in two information settings, with the ceiling set by the bias bound.
    # Methods:
    # 1. 600 episodes per setting on seeds not used before, the same for every policy.
    # 2. RL points average three training seeds.
    # 3. Bars: 95% bootstrap intervals over episodes.
    # 4. Dashed line: episodes with a door that endless scanning could certify.
    d = load("rl/final.json")["rows"]; fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.1), layout="constrained")
    S = {"rule": ("Rule", GREY, "o"), "rule+stop": ("Rule + early stop", TEAL, "s"), "expected-time": ("Expected-time planner", ORANGE, "D"),
         "v2-A": ("RL, Report 3 weights", "#8E2C6B", "v"), "PPO (privileged)": ("RL retrained, leaked inputs", "#6C8EBF", "^"), "PPO (robot)": ("RL retrained, robot inputs", BLUE, "P")}
    for a, t, ti in ((ax[0], "privileged", "Report 4 setting (leaked inputs)"), (ax[1], "robot", "Robot-available inputs only")):
        for x in (x for x in d if x["tag"] == t):
            lab, c, mk = S[x["policy"]]; u, v = x["scans_per_door"], 100 * x["success"]
            a.errorbar(u, v, xerr=[[u - x["scans_per_door_ci"][0]], [x["scans_per_door_ci"][1] - u]], yerr=[[v - 100 * x["success_ci"][0]], [100 * x["success_ci"][1] - v]],
                       color=c, marker=mk, ms=7, lw=1, label=lab)
        cap = 100 * next(x for x in d if x["tag"] == t)["ceiling"]; a.axhline(cap, color=INK, ls="--", lw=1)
        a.set_title(ti); a.set_xlabel("Scans per door"); a.text(a.get_xlim()[1], cap + 0.5, "best any policy can do", ha="right", fontsize=8)
    ax[0].set_ylabel("Missions completed (%)"); h, l = ax[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside lower center", ncols=3); save(fig, "fig_rl_final")


if __name__ == "__main__":
    for n in sys.argv[1:] or ["atlas", "select", "travel", "checks", "diag", "final"]:
        globals()[n]()
