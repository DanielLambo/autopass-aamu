# Copied verbatim from data/2026-12-15/analysis/scripts/common.py (Tuesday loader; data/ is not in git).
import sys, site; sys.path.insert(0, site.getusersitepackages())
from pathlib import Path
import numpy as np
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
TS = get_typestore(Stores.ROS2_FOXY)
def stamp(h): return h.stamp.sec + h.stamp.nanosec*1e-9
def parse_cloud(m):
    """Return xyz (N,3 float64), intensity, per-point time (raw only), from 32-byte points; drops exact-zero padding."""
    B = np.frombuffer(m.data, dtype=np.uint8).reshape(-1, m.point_step)
    xyz = B[:, :12].copy().view(np.float32).reshape(-1, 3).astype(np.float64)
    I = B[:, 16:20].copy().view(np.float32).ravel()
    T = B[:, 24:28].copy().view(np.float32).ravel()
    keep = np.any(xyz != 0, axis=1)
    return xyz[keep], I[keep], T[keep], int((~keep).sum())
def quat_to_R(x, y, z, w):
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
def R_to_quat(R):
    w = np.sqrt(max(0, 1+R[0,0]+R[1,1]+R[2,2]))/2; x=(R[2,1]-R[1,2])/(4*w); y=(R[0,2]-R[2,0])/(4*w); z=(R[1,0]-R[0,1])/(4*w)
    return np.array([x,y,z,w])
def slerp(q0, q1, a):
    d = np.dot(q0, q1)
    if d < 0: q1, d = -q1, -d
    if d > 0.9995: q = q0 + a*(q1-q0); return q/np.linalg.norm(q)
    th = np.arccos(d); return (np.sin((1-a)*th)*q0 + np.sin(a*th)*q1)/np.sin(th)
class Odom:
    def __init__(self, t, p, q): self.t, self.p, self.q = np.asarray(t), np.asarray(p), np.asarray(q)
    def at(self, s):
        i = int(np.clip(np.searchsorted(self.t, s), 1, len(self.t)-1)); t0, t1 = self.t[i-1], self.t[i]
        a = float(np.clip((s-t0)/(t1-t0) if t1 > t0 else 0, 0, 1))
        return self.p[i-1]*(1-a)+self.p[i]*a, quat_to_R(*slerp(self.q[i-1], self.q[i], a)), min(abs(s-t0), abs(s-t1))
def read_odom(r):
    con = [c for c in r.connections if c.topic == '/utlidar/robot_odom']; t=[];p=[];q=[]
    for c, _, raw in r.messages(connections=con):
        m = r.deserialize(raw, c.msgtype); P=m.pose.pose.position; Q=m.pose.pose.orientation
        t.append(stamp(m.header)); p.append([P.x,P.y,P.z]); q.append([Q.x,Q.y,Q.z,Q.w])
    o = np.argsort(t, kind='stable'); return Odom(np.array(t)[o], np.array(p)[o], np.array(q)[o])
def kabsch(A, B):
    """R,t minimizing |R A + t - B|"""
    ca, cb = A.mean(0), B.mean(0); H = (A-ca).T @ (B-cb); U,S,Vt = np.linalg.svd(H)
    D = np.diag([1,1,np.sign(np.linalg.det(Vt.T@U.T))]); R = Vt.T@D@U.T; return R, cb - R@ca
def fit_plane(P):
    c = P.mean(0); _,_,Vt = np.linalg.svd(P-c, full_matrices=False); n = Vt[2]; return n, -n@c
def ransac_plane(P, thr, iters=500, rng=None):
    rng = rng or np.random.default_rng(0); best = None
    for _ in range(iters):
        s = P[rng.choice(len(P), 3, replace=False)]; n = np.cross(s[1]-s[0], s[2]-s[0]); nn = np.linalg.norm(n)
        if nn < 1e-9: continue
        n /= nn; d = -n@s[0]; inl = np.abs(P@n+d) < thr
        if best is None or inl.sum() > best.sum(): best = inl
    n, d = fit_plane(P[best]); inl = np.abs(P@n+d) < thr
    n, d = fit_plane(P[inl]); return n, d, np.abs(P@n+d) < thr
