"""Agent-specific routes from one agent-independent passability map.

The map stores geometry only: for each opening a fused width, the information behind it and a bias bound.
Nothing in it depends on who will travel. An agent profile arrives at query time.

1. Simultaneous bound.  Over all M openings in the map, keep one lower width bound per opening,
       L_e = w_hat_e - B_e - u(V_e; alpha / M) / V_e                     (u: mixture boundary, shield.py)
   If every |bias_e| <= B_e and the noise model holds, then P(some w_e < L_e) <= alpha (union bound over
   openings, Ville over stopping times). On that one event every route built from openings with L_e >= w_A
   is truly passable, for every agent, every start and goal, and however the route was chosen.
   Splitting alpha over the openings of the *chosen* route (shield.route_alpha) does not give this: the
   planner picks the route from the same noisy widths, so it favours openings that read too wide.

2. Route atlas.  For one start and goal the best route is a step function of the required width. Starting at
   width 0, the best route stays best up to its own bottleneck min L_e, then the next one takes over. At
   most M + 1 routes answer every possible agent.

3. Adaptive travel.  Openings that are neither certified nor ruled out stay FLAG. P(e passable | map, w_A)
   comes from the stored interval, so the same map gives each agent its own probabilities, and the traveller
   chooses between the certified detour and trying a FLAG opening (a Canadian Traveller Problem), with a cost
   per dead end that belongs to the agent.
"""
from dataclasses import dataclass, field
from functools import lru_cache
import math

import numpy as np

from .shield import z_threshold, alpha_from_z, variance_inflation

ALPHA = alpha_from_z(2.0)          # 2.28%, the error level used since Report 2


# ------------------------------------------------------------------------------------------ profiles
@dataclass(frozen=True)
class Profile:
    name: str
    width_cm: float                # required clear width
    speed: float = 0.8             # m/s                                 (assumed)
    dead_end_s: float = 30.0       # s lost turning around at an opening that does not fit (assumed)


PROFILES = (Profile("Walker", 66.0, 0.6, 15.0), Profile("Manual wheelchair", 76.2, 0.8, 30.0),
            Profile("ADA default", 81.3, 0.8, 30.0), Profile("Power wheelchair", 86.4, 1.0, 45.0),
            Profile("Hospital bed", 106.7, 0.6, 120.0))


# ------------------------------------------------------------------------------------------ the map
@dataclass
class Entry:
    """One opening as stored. rooms: the two spaces it joins. calibrated=False: this type of opening has no
    calibration data, so its bias bound means nothing and it can never be certified."""
    id: object
    xy: tuple
    rooms: tuple
    width_cm: float
    V: float                       # information 1/SE^2 (1/cm^2), correlation already accounted for
    B: float                       # bias bound, cm
    kind: str = "gap"
    calibrated: bool = True


def lower_bound(e, alpha):
    if not e.calibrated or not e.V > 0:
        return -math.inf
    return e.width_cm - e.B - z_threshold(e.V, "mixture", alpha=alpha) / math.sqrt(e.V)


def upper_bound(e, alpha):
    if not e.calibrated or not e.V > 0:
        return math.inf
    return e.width_cm + e.B + z_threshold(e.V, "mixture", alpha=alpha) / math.sqrt(e.V)


def p_passable(e, w_A):
    """P(w >= w_A | stored width) with a flat prior on w, bias uniform on [-B, B] and Gaussian noise."""
    if not e.calibrated or not e.V > 0:
        return 0.5
    s, m = 1 / math.sqrt(e.V), e.width_cm - w_A
    if e.B <= 0:
        return 0.5 * math.erfc(-m / s / math.sqrt(2))
    G = lambda x: x * 0.5 * math.erfc(-x / math.sqrt(2)) + math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
    return min(1.0, max(0.0, s / (2 * e.B) * (G((m + e.B) / s) - G((m - e.B) / s))))


# ------------------------------------------------------------------------------------------ route graph
def _dijkstra(D, room, allow, src):
    """Shortest distances from node src. Nodes 2e and 2e+1 are the two sides of opening e; nodes in the same
    room are joined by D; the two sides of e are joined (cost 0) only when allow[e]."""
    n = len(room)
    dist, prev, done = np.full(n, np.inf), np.full(n, -1), np.zeros(n, np.bool_)
    dist[src] = 0.0
    for _ in range(n):
        u, best = -1, np.inf
        for i in range(n):
            if not done[i] and dist[i] < best:
                u, best = i, dist[i]
        if u < 0:
            break
        done[u] = True
        for v in range(n):
            if not done[v] and room[v] == room[u] and best + D[u, v] < dist[v]:
                dist[v], prev[v] = best + D[u, v], u
        if u // 2 < len(allow) and allow[u // 2] and dist[u ^ 1] > best:
            dist[u ^ 1], prev[u ^ 1] = best, u
    return dist, prev


try:
    from numba import njit
    _dijkstra = njit(cache=True)(_dijkstra)
except ImportError:
    pass


class RouteGraph:
    """Openings, plus one start and one goal, as a graph over spaces. Distances inside a space are straight
    lines (rooms are taken as convex and clear)."""

    def __init__(self, entries, start, goal):
        """start, goal: ((x, y), room)"""
        self.entries, self.M = list(entries), len(entries)
        xy, room = [], []
        for e in self.entries:
            xy += [e.xy, e.xy]; room += list(e.rooms)
        xy += [start[0], goal[0]]; room += [start[1], goal[1]]
        P = np.asarray(xy, float)
        self.room = np.asarray(room, np.int64)
        self.D = np.hypot(*(P[:, None] - P[None]).transpose(2, 0, 1))
        self.S, self.G = 2 * self.M, 2 * self.M + 1

    def shortest(self, allow, src=None):
        """(length m, [opening indices]) of the shortest route using only allowed openings; (inf, None) if none."""
        dist, prev = _dijkstra(self.D, self.room, np.asarray(allow, bool), self.S if src is None else src)
        if not np.isfinite(dist[self.G]):
            return math.inf, None
        used, v = [], self.G
        while prev[v] >= 0:
            u = prev[v]
            if u // 2 == v // 2 and u // 2 < self.M:
                used.append(int(u // 2))
            v = u
        return float(dist[self.G]), used[::-1]

    def distances(self, allow, src):
        return _dijkstra(self.D, self.room, np.asarray(allow, bool), src)[0]


# ------------------------------------------------------------------------------------------ planners
def bounds(entries, alpha=ALPHA):
    """Simultaneous (L, U) over the whole map: alpha / M per opening and side."""
    a = alpha / max(len(entries), 1)
    return np.array([lower_bound(e, a) for e in entries]), np.array([upper_bound(e, a) for e in entries])


def certified_route(g, w_A, alpha=ALPHA, L=None):
    """Shortest route whose every opening is certified for w_A with the map-wide budget."""
    L = bounds(g.entries, alpha)[0] if L is None else L
    return g.shortest(L >= w_A)


def route_split(g, w_A, alpha=ALPHA, n_max=12):
    """The Report 4 allocation, given its best case: shortest route with n openings each certified at
    alpha / n, over n. NOT valid when the route is chosen from the same map (kept as a comparison)."""
    best = (math.inf, None)
    for n in range(0, n_max + 1):
        ok = np.array([lower_bound(e, alpha / max(n, 1)) >= w_A for e in g.entries])
        r = _hop_bounded(g, ok, n)
        if r[0] < best[0] - 1e-9:
            best = r
    return best


def _hop_bounded(g, ok, n):
    """Shortest route through at most n openings."""
    inf = math.inf
    cost = {g.S: (0.0, ())}                      # node -> (length, openings) after exactly k crossings
    room_nodes = lambda u: np.flatnonzero(g.room == g.room[u])
    best = (inf, None)
    for k in range(n + 1):
        nxt = {}
        for u, (c, used) in cost.items():
            for v in room_nodes(u):
                if v == g.G and c + g.D[u, v] < best[0]:
                    best = (float(c + g.D[u, v]), list(used))
                elif v < 2 * g.M and ok[v // 2] and v != u:
                    t = v ^ 1
                    if c + g.D[u, v] < nxt.get(t, (inf,))[0]:
                        nxt[t] = (c + g.D[u, v], used + (int(v // 2),))
        cost = nxt
    return best


class RouteAtlas:
    """All best certified routes for one start and goal, as a step function of the required width."""

    def __init__(self, g, alpha=ALPHA):
        self.L = bounds(g.entries, alpha)[0]
        self.steps, w = [], 0.0                  # (largest width served, length, openings)
        while True:
            d, used = g.shortest(self.L > w) if self.steps else g.shortest(self.L >= 0.0)
            if used is None:
                break
            top = min((self.L[i] for i in used), default=math.inf)
            self.steps.append((float(top), d, used))
            if not math.isfinite(top):
                break
            w = top

    def query(self, w_A):
        for top, d, used in self.steps:
            if w_A <= top:
                return d, used
        return math.inf, None


# ------------------------------------------------------------------------------------------ adaptive travel
GIVE_UP_S = 600.0                  # s, cost of not arriving (assumed)


def _relevant(g, known, p, src, k_max):
    """FLAG openings worth reasoning about: those on the successive optimistic shortest routes."""
    allow = known | (p > 0)
    rel = []
    for _ in range(k_max):
        d, used = g.shortest(allow, src)
        if used is None:
            break
        new = [i for i in used if not known[i]]
        if not new:
            break
        rel += [i for i in new if i not in rel]
        allow = allow.copy(); allow[min(new, key=lambda i: p[i])] = False
        if len(rel) >= k_max:
            break
    return rel[:k_max]


def next_opening(g, known, p, src, prof, k_max=5, give_up=GIVE_UP_S):
    """Exact expected-time decision over the relevant FLAG openings. Returns (value s, opening side or None).
    None means: go to the goal through known openings, or give up if there is no way."""
    rel = _relevant(g, known, p, src, k_max)
    bit = {e: i for i, e in enumerate(rel)}

    @lru_cache(None)
    def dists(node, opened):
        allow = known.copy()
        for e in rel:
            if opened >> bit[e] & 1:
                allow[e] = True
        return g.distances(allow, node) / prof.speed

    @lru_cache(None)
    def V(node, opened, closed):
        d = dists(node, opened)
        best, arg = min(d[g.G], give_up), None
        for e in rel:
            if (opened | closed) >> bit[e] & 1:
                continue
            side = 2 * e if d[2 * e] <= d[2 * e + 1] else 2 * e + 1
            if not d[side] < best:                # even a free pass could not beat the best option
                continue
            b = 1 << bit[e]
            val = d[side] + p[e] * V(side ^ 1, opened | b, closed)[0] \
                + (1 - p[e]) * (prof.dead_end_s + V(side, opened, closed | b)[0])
            if val < best - 1e-9:
                best, arg = val, side
        return best, arg

    return V(src, 0, 0)


def travel(g, prof, true_w, policy, alpha=ALPHA, LU=None):
    """Drive one trip. An opening's true passability is revealed when the agent reaches it.

    certified    certified route only, refuse otherwise
    optimistic   shortest route treating every FLAG opening as open, replan after a dead end
    expected     minimise expected time over the FLAG openings (next_opening)
    Returns dict(arrived, time_s, dead_ends, refused).
    """
    L, U = bounds(g.entries, alpha) if LU is None else LU
    w_A = prof.width_cm
    known = L >= w_A
    p = np.array([0.0 if U[i] < w_A else p_passable(e, w_A) for i, e in enumerate(g.entries)])
    p[known] = 1.0
    node, t, dead = g.S, 0.0, 0
    if policy == "certified":
        d, used = g.shortest(known)
        if used is None:
            return dict(arrived=False, time_s=0.0, dead_ends=0, refused=True)
        bad = any(true_w[i] < w_A for i in used)
        return dict(arrived=not bad, time_s=d / prof.speed, dead_ends=int(bad), refused=False)
    for _ in range(4 * g.M + 4):
        if policy == "optimistic":
            d, used = g.shortest(known | (p > 0), node)
            if used is None:
                return dict(arrived=False, time_s=t, dead_ends=dead, refused=dead == 0)
            tgt = next((i for i in used if not known[i]), None)
            side = None
            if tgt is not None:
                dd = g.distances(known, node)
                side = 2 * tgt if dd[2 * tgt] <= dd[2 * tgt + 1] else 2 * tgt + 1
        else:
            side = next_opening(g, known, p, node, prof)[1]
        dd = g.distances(known, node)
        if side is None:
            if not np.isfinite(dd[g.G]):
                return dict(arrived=False, time_s=t, dead_ends=dead, refused=dead == 0)
            bad = [i for i in g.shortest(known, node)[1] if true_w[i] < w_A]
            t += dd[g.G] / prof.speed
            if not bad:
                return dict(arrived=True, time_s=t, dead_ends=dead, refused=False)
            return dict(arrived=False, time_s=t, dead_ends=dead + 1, refused=False)     # a wrong certificate
        e = side // 2
        t += dd[side] / prof.speed
        if true_w[e] >= w_A:
            known = known.copy(); known[e] = True; node = side ^ 1
        else:
            p[e] = 0.0; dead += 1; t += prof.dead_end_s; node = side
    raise RuntimeError("trip did not end")


# ------------------------------------------------------------------------------------------ simulated floors
@dataclass
class Floor:
    xs: np.ndarray                 # room grid lines
    ys: np.ndarray
    xy: np.ndarray                 # opening centres (M, 2)
    rooms: np.ndarray              # (M, 2)
    w: np.ndarray                  # true clear widths, cm

    def random_point(self, rng):
        i, j = rng.integers(len(self.xs) - 1), rng.integers(len(self.ys) - 1)
        x = rng.uniform(self.xs[i] + 0.6, self.xs[i + 1] - 0.6)
        y = rng.uniform(self.ys[j] + 0.6, self.ys[j + 1] - 0.6)
        return (float(x), float(y)), int(j * (len(self.xs) - 1) + i)


def sample_widths(rng, n):
    """Clear widths in cm, independent of any agent. ASSUMED mix (not a survey of ETB): 45% 32-34 in doors,
    25% 36 in doors, 15% narrow or partly blocked, 15% double doors and wide gaps."""
    lo = np.array([76.0, 86.0, 62.0, 100.0]); hi = np.array([86.0, 94.0, 76.0, 150.0])
    k = rng.choice(4, n, p=[0.45, 0.25, 0.15, 0.15])
    return rng.uniform(lo[k], hi[k])


def make_floor(rng, nx=5, ny=4, p_open=0.75):
    """nx x ny rooms of 4-7 m; each shared wall has one opening with probability p_open; all rooms reachable."""
    while True:
        xs = np.concatenate([[0], np.cumsum(rng.uniform(4, 7, nx))])
        ys = np.concatenate([[0], np.cumsum(rng.uniform(4, 7, ny))])
        xy, rooms = [], []
        for j in range(ny):
            for i in range(nx):
                r = j * nx + i
                if i + 1 < nx and rng.random() < p_open:
                    xy.append((xs[i + 1], rng.uniform(ys[j] + 0.9, ys[j + 1] - 0.9))); rooms.append((r, r + 1))
                if j + 1 < ny and rng.random() < p_open:
                    xy.append((rng.uniform(xs[i] + 0.9, xs[i + 1] - 0.9), ys[j + 1])); rooms.append((r, r + nx))
        par = list(range(nx * ny))
        def find(a):
            while par[a] != a:
                a = par[a]
            return a
        for a, b in rooms:
            par[find(a)] = find(b)
        if len({find(a) for a in range(nx * ny)}) == 1:
            return Floor(xs, ys, np.array(xy), np.array(rooms), sample_widths(rng, len(xy)))


def survey(floor, rng, noise, n_sweeps=25, d=1.2, bias=None, bias_scale=1.0):
    """One robot survey: n_sweeps from d metres at every opening, measured sigma_w(d), AR(1) phi, and one bias
    per opening ~ U(-B, B) * bias_scale (bias_scale > 1 breaks the assumption the bound rests on)."""
    s, phi, B = noise["a"] * d ** noise["p"], noise["phi"], noise["B"]
    M = len(floor.w)
    beta = rng.uniform(-B, B, M) * bias_scale if bias is None else np.broadcast_to(bias, M)
    e = rng.standard_normal((M, n_sweeps))
    for k in range(1, n_sweeps):
        e[:, k] = phi * e[:, k - 1] + math.sqrt(1 - phi ** 2) * e[:, k]
    w_hat = floor.w + beta + s * e.mean(1)
    V = n_sweeps / s ** 2 / variance_inflation(phi)
    return [Entry(i, tuple(floor.xy[i]), tuple(int(r) for r in floor.rooms[i]), float(w_hat[i]), V, B)
            for i in range(M)]
