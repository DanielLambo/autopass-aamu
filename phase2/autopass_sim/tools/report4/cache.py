"""Decode each bag once: deskewed clouds (odom frame, zero padding stripped) + odom, indexed by
RELATIVE BAG RECEIVE TIME (header stamps are unreliable). -> data/2026-12-17/cache/<bag>.npz"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from common import AnyReader, TS, parse_cloud
D = Path.home() / 'autopass/data/2026-12-17'; C = D / 'cache'; C.mkdir(exist_ok=True)
for name in sys.argv[1:]:
    pts, off, tc, nz = [], [0], [], []
    to, P, Q, V = [], [], [], []
    with AnyReader([D / name], default_typestore=TS) as r:
        t0 = r.start_time
        for c, t, raw in r.messages():
            m = r.deserialize(raw, c.msgtype)
            if c.topic == '/utlidar/cloud_deskewed':
                xyz, _, _, z = parse_cloud(m); pts.append(xyz.astype(np.float32)); off.append(off[-1] + len(xyz))
                tc.append((t - t0) * 1e-9); nz.append(z)
            elif c.topic == '/utlidar/robot_odom':
                p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
                to.append((t - t0) * 1e-9); P.append([p.x, p.y, p.z]); Q.append([q.x, q.y, q.z, q.w]); V.append([v.x, v.y, v.z])
    np.savez(C / f'{name}.npz', pts=np.concatenate(pts), off=np.array(off), tc=np.array(tc), nzero=np.array(nz),
             to=np.array(to), p=np.array(P), q=np.array(Q), v=np.array(V))
    n = np.diff(off); print(name, len(tc), 'clouds, real pts min/med/max', n.min(), int(np.median(n)), n.max(), 'zeros/msg', int(np.median(nz)), flush=True)
