"""Step 0: inventory of data/2026-12-17 bags -> manifest.csv (opens every bag with rosbags)."""
import csv, hashlib, sqlite3, sys
from pathlib import Path
from rosbags.highlevel import AnyReader
from rosbags.typesys import Stores, get_typestore
TS = get_typestore(Stores.ROS2_FOXY)
D = Path.home() / 'autopass/data/2026-12-17'
EXPECT_GB = dict(static_F01=1.1, walk_A=3.5, walk_B=3.5, walk_C=3.5, walk_C_earlier=3.5, walk_F05b=0.9, walk_F05c=0.9)
EXPECT_S = dict(static_F01=149, walk_A=480, walk_B=480, walk_C=480, walk_C_earlier=480, walk_F05b=120, walk_F05c=120)
TOP = ['/utlidar/cloud', '/utlidar/cloud_deskewed', '/utlidar/imu', '/utlidar/robot_odom']
rows = []
for name in EXPECT_GB:
    d = D / name
    dbs = sorted(d.glob('*.db3'))
    if not dbs:
        rows.append(dict(bag=name, status='MISSING')); print(name, 'MISSING'); continue
    db = dbs[0]; size = db.stat().st_size
    h = hashlib.sha256()
    with open(db, 'rb') as f:
        for ch in iter(lambda: f.read(1 << 24), b''): h.update(ch)
    qc = sqlite3.connect(f'file:{db}?mode=ro', uri=True).execute('pragma quick_check').fetchone()[0]
    with AnyReader([d], default_typestore=TS) as r:
        cnt = {c.topic: c.msgcount for c in r.connections}
        dur = r.duration / 1e9
        ok = True
        for c in r.connections:  # deserialize first and last message of each topic
            con = [c]; first = last = None
            for i, (cc, t, raw) in enumerate(r.messages(connections=con)):
                if first is None: first = raw
                last = raw
            for raw in (first, last):
                try: r.deserialize(raw, c.msgtype)
                except Exception as e: ok = False; print(name, c.topic, 'deserialize FAIL', e)
    flags = []
    if size < 0.85 * EXPECT_GB[name] * 1e9: flags.append('small')
    if dur < 0.85 * EXPECT_S[name]: flags.append('short')
    if any(cnt.get(t, 0) == 0 for t in TOP): flags.append('empty_topic')
    if qc != 'ok' or not ok: flags.append('corrupt')
    row = dict(bag=name, status='ok' if not flags else ';'.join(flags), duration_s=round(dur, 2), size_bytes=size,
               sha256=h.hexdigest(), **{t.split('/')[-1]: cnt.get(t, 0) for t in TOP},
               cloud_hz=round(cnt.get('/utlidar/cloud_deskewed', 0) / dur, 2), sqlite_quick_check=qc,
               metadata='reconstructed', file=str(db.relative_to(D)))
    rows.append(row); print(row, flush=True)
keys = ['bag', 'status', 'duration_s', 'size_bytes', 'cloud', 'cloud_deskewed', 'imu', 'robot_odom', 'cloud_hz',
        'sqlite_quick_check', 'metadata', 'file', 'sha256']
with open(D / 'manifest.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, keys); w.writeheader(); [w.writerow({k: r.get(k, '') for k in keys}) for r in rows]
