"""RobotEnv: AutoPassEnv restricted to what the Go2 can know, with the sensor noise measured on Dec 17.

AutoPassEnv (Reports 3 and 4) gives the policy five things a robot does not have. Each has a switch here,
so its effect can be measured on its own.

  leak                                                         switch that removes it
  1. psi is computed from the TRUE opening width, so            geom="belief"
     w = 2 (|dx| - tan(psi)(r + dy)) can be solved from
     one observation; the psi <= 12.5 deg trust gate uses it too
  2. the planning grid is cut with the true opening width       geom="belief"
  3. door centres are known before anything was detected        detect=True
  4. widths are drawn around w_A, and exactly one door is       widths="independent"
     always clearly passable, so "the others" can be inferred
  5. the edge-density window is centred on the true stop tips   noise=... (density is not used)

noise=dict(a, p, B, phi): one sweep of a door returns  w + beta + a d^p e_t,  beta ~ U(-B, B) fixed per
door and episode, e_t unit AR(1) with lag-1 correlation phi. Same model as tools/report4/s4_measured.py.
noise=None keeps the ray-cast LiDAR of Report 3.

What stays privileged, on purpose: walls and furniture are known (a floor plan), and the simulated bias
never leaves +/-B, so "no unsafe commits" is a property of the simulator, not a finding.
"""
from dataclasses import replace
import numpy as np

from autopass_sim.mission import Obs
from autopass_sim.planners import astar, resample
from autopass_sim.sensor import view_geometry, jambs_visible
from autopass_sim.world import World
from .env import AutoPassEnv, OBS_GLOBAL, OBS_DOOR, N_MAX, K

NOMINAL_W = 0.90          # m, assumed opening width before anything is measured
POS_SD = 0.03             # m, error of a detected opening's centre (assumed)


class MeasuredModel:
    """Same interface as ObsModel (non-density branch) with sigma_w(d) = a d^p and a constant bias bound."""
    density = False

    def __init__(self, noise, base):
        self.a_w, self.p_w, self.b_res, self.b_max = noise["a"], noise["p"], noise["B"], noise["B"]
        self.psi_safe, self.d_max, self.floor = base.psi_safe, base.d_max, 0.0
        self.q_max = 1.0 / self.sigma(0.75) ** 2

    def sigma(self, d):
        return float(self.a_w * max(float(d), 0.3) ** self.p_w)

    def b0(self, d):
        return 0.0

    def trusted(self, d, psi):
        return d <= self.d_max and psi <= self.psi_safe


def independent_widths(rng, n):
    """Clear widths (m) that do not depend on who asks. ASSUMED mix of common openings:
    45% 32-34 in doors, 25% 36 in doors, 15% narrow or partly blocked, 15% double doors and gaps."""
    lo = np.array([0.76, 0.86, 0.62, 1.00]); hi = np.array([0.86, 0.94, 0.76, 1.50])
    k = rng.choice(4, n, p=[0.45, 0.25, 0.15, 0.15])
    return rng.uniform(lo[k], hi[k])


class RobotEnv(AutoPassEnv):
    def __init__(self, noise=None, geom="belief", detect=True, widths="independent", shield_rule="mixture", **kw):
        super().__init__(**kw)
        assert geom in ("true", "belief") and widths in ("agent", "independent")
        self.noise, self.geom, self.detect, self.widths = noise, geom, detect, widths
        self.cfg.shield_mode = shield_rule
        if noise is not None:
            self.model = MeasuredModel(noise, self.model)
            self.cfg.ar1_phi = noise["phi"]

    # ---------------------------------------------------------------- what is known about the openings
    def _planning_world(self):
        if self.widths == "independent":          # first hook after the world exists: redraw the widths
            rng = np.random.default_rng(int(self.srng.integers(2 ** 31)))
            for d, w in zip(self.world.doors, independent_widths(rng, len(self.world.doors))):
                d.w = float(w)
            self.world.build()
        self._meas, self._raw = {}, {d.id: [] for d in self.world.doors}      # _meas: [bias, AR(1) state]
        if self.noise is not None:
            B = self.noise["B"]
            self._meas = {d.id: [float(self.srng.uniform(-B, B)), None] for d in self.world.doors}
        self.detected = set() if self.detect else {d.id for d in self.world.doors}
        prng = np.random.default_rng(int(self.srng.integers(2 ** 31)))
        self._dpos = {d.id: prng.normal(0, POS_SD) if self.detect else 0.0 for d in self.world.doors}
        self._patrol = None
        if self.geom == "true":
            return self.world
        w = self.world                            # same walls and furniture, every opening at the nominal width
        return World(w.layout, w.W, w.H, w.wall_y, [replace(d, w=NOMINAL_W) for d in w.doors], w.boxes,
                     w.start, w.goal, w.res, w.inflate).build()

    def _believed(self, d):
        """The opening as the robot believes it: detected centre, mean measured width (nominal if none)."""
        if self.geom == "true":
            return d
        r = self._raw[d.id]
        return replace(d, xc=d.xc + self._dpos[d.id], w=float(np.mean(r)) / 100 if r else NOMINAL_W)

    def _view(self, d, pos):
        return view_geometry(self._believed(d), pos)

    # ---------------------------------------------------------------- sensing
    def _sense(self, pos):
        if self.noise is None:
            n0 = {k: len(v) for k, v in self.memory.items()}
            super()._sense(pos)
            for d in self.world.doors:
                for o in self.memory[d.id][n0[d.id]:]:
                    self._raw[d.id].append(o.m + self.w_A)
                    dist, psi = self._view(d, pos)
                    seen = jambs_visible(self.world, d, pos)
                    o.geom_ok = bool(self.model.trusted(dist, psi)); o.trusted = o.geom_ok and seen
                    if seen:
                        self.detected.add(d.id)
            return
        nz = self.noise
        for d in self.world.doors:
            if not (pos[1] < d.yw - 0.05 and view_geometry(d, pos)[0] <= self.model.d_max):
                continue
            seen = jambs_visible(self.world, d, pos)     # physical: did both edges return points
            s, z = self._meas[d.id], float(self.srng.standard_normal())
            s[1] = z if s[1] is None else nz["phi"] * s[1] + np.sqrt(1 - nz["phi"] ** 2) * z
            beta, e = s
            if not seen:
                continue
            self.detected.add(d.id)
            dist, psi = self._view(d, pos)
            sig = self.model.sigma(dist)
            est = d.w * 100 + beta + sig * e
            self._raw[d.id].append(est)
            ok = bool(self.model.trusted(dist, psi))
            self.memory[d.id].append(Obs(est - self.w_A, sig, dist, psi, ok, self.model.b_res, ok))

    # ---------------------------------------------------------------- discovery walk
    def open_doors(self):
        return [i for i in super().open_doors() if self.doors[i].id in self.detected]

    def _patrol_points(self):
        """A walk along the door wall, 2 m out, towards the nearer end first. The same for every policy."""
        w = self.world
        y = max(w.wall_y - 2.0, 0.5 * w.wall_y)
        xs = np.arange(0.8, w.W - 0.7, 1.0)
        if self.pos[0] > w.W / 2:
            xs = xs[::-1]
        pts = [self._snap(np.array([x, y])) for x in xs]
        return [p for p in pts if p is not None]

    def _discover(self):
        """With no detected open door left, follow the patrol until one appears or the wall is covered."""
        while not self.open_doors():
            if self._patrol is None:
                self._patrol = self._patrol_points()
            if not self._patrol or self.sim_time >= self.max_time:
                return False
            path = astar(self.world, self.pos, self._patrol.pop(0), np.ones_like(self.world.free, float),
                         free=self.free_near)
            if path is None or len(path) < 2:
                continue
            pts, s = resample(path, self.cfg.step)
            for p in pts[1:]:
                if not self.budget_spent():
                    self._sense(p); self.scans += 1
            self.path_len += float(s[-1]); self.sim_time += float(s[-1]) / self.cfg.speed
            self.pos = pts[-1]
        return True

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        if self.detect:
            self._discover()
            self.route = {i: self._route_len(i) for i in range(len(self.doors))}
            obs, info = self._obs(), self._info(None, 0.0)
        info["passable"] = self.passable()
        return obs, info

    def passable(self):
        """Ground truth for scoring only: indices of doors this agent fits through."""
        return [i for i, d in enumerate(self.doors) if d.w * 100 >= self.w_A]

    def resolvable(self):
        """Scoring only: doors that endless sweeps could certify, w + beta - B >= w_A. No policy that respects
        the shield can pass any other door, so this caps the success rate."""
        B = self.noise["B"]
        return [i for i, d in enumerate(self.doors) if d.w * 100 + self._meas[d.id][0] - B >= self.w_A]

    def step(self, action):
        obs, r, term, trunc, info = super().step(action)
        if self.detect and not term and not trunc and not self.open_doors():
            t0 = self.sim_time
            found = self._discover()
            r -= self.time_cost * (self.sim_time - t0)
            self.route = {i: self._route_len(i) for i in range(len(self.doors))}
            term, trunc = not found and self.sim_time < self.max_time, self.sim_time >= self.max_time
            info = self._info("flag" if term else "timeout" if trunc else None, 0.0)
            obs = self._obs()
        info["passable"] = self.passable()
        return obs, float(r), term, trunc, info

    def action_masks(self):
        m = super().action_masks()
        for i, d in enumerate(self.doors):
            if d.id not in self.detected:
                m[i * K:(i + 1) * K] = False
                m[self.A_COMMIT + i] = m[self.A_REJECT + i] = False
        return m

    def _obs(self):
        o = super()._obs()
        for i, d in enumerate(self.doors[:N_MAX]):
            j = OBS_GLOBAL + i * OBS_DOOR
            if d.id not in self.detected:
                o[j:j + OBS_DOOR] = 0.0
            elif self.geom == "belief":
                b = self._believed(d)
                dist, psi = view_geometry(b, self.pos)
                o[j + 2] = (b.xc - self.pos[0]) / 10
                o[j + 4], o[j + 5] = dist / 5, psi / 90
                o[j + 6] = float(self.model.trusted(dist, psi) and jambs_visible(self.world, d, self.pos))
        return o
