"""Step -1: copy loose Drive-downloaded .db3 files into data/2026-12-17/<name>/ and
reconstruct a Foxy (v4) metadata.yaml from the sqlite topics/messages tables
(the Drive zip part that held the original metadata.yaml files was not downloaded)."""
import shutil, sqlite3, sys
from pathlib import Path
DL = Path.home() / 'Downloads'; T = DL / 'tmp_extract_20261217'
OUT = Path.home() / 'autopass/data/2026-12-17'
SRC = {  # name -> source file (chosen copy)
    'static_F01': T / 'drive-download-20261217T204205Z-1-005/static_F01_0.db3',
    'walk_A': DL / 'walk_A_0-002.db3',
    'walk_B': DL / 'walk_B_0-004.db3',
    'walk_C': DL / 'walk_C_0-003.db3',
    'walk_C_earlier': DL / 'walk_C_0(1)-006.db3',   # second distinct recording named walk_C_0.db3
    'walk_F05b': T / 'drive-download-20261217T204205Z-1-007/walk_F05b_0.db3',
    'walk_F05c': DL / 'walk_F05c_0.db3',
}
def meta(db, fname):
    con = sqlite3.connect(f'file:{db}?mode=ro', uri=True); c = con.cursor()
    tops = list(c.execute('select id,name,type,serialization_format,offered_qos_profiles from topics'))
    cnt = {r[0]: r[1] for r in c.execute('select topic_id,count(*) from messages group by topic_id')}
    t0, t1 = c.execute('select min(timestamp),max(timestamp) from messages').fetchone()
    L = ['rosbag2_bagfile_information:', '  version: 4', '  storage_identifier: sqlite3',
         '  relative_file_paths:', f'    - {fname}', '  duration:', f'    nanoseconds: {t1-t0}',
         '  starting_time:', f'    nanoseconds_since_epoch: {t0}', f'  message_count: {sum(cnt.values())}',
         '  topics_with_message_count:']
    for i, n, ty, ser, qos in tops:
        q = (qos or '').replace('\\', '\\\\').replace('"', '\\"').replace('\n', '\\n')
        L += ['    - topic_metadata:', f'        name: {n}', f'        type: {ty}',
              f'        serialization_format: {ser}', f'        offered_qos_profiles: "{q}"',
              f'      message_count: {cnt.get(i, 0)}']
    L += ['  compression_format: ""', '  compression_mode: ""', '# RECONSTRUCTED from the .db3 by tools/report4/organize.py (original metadata.yaml not downloaded)']
    return '\n'.join(L) + '\n'
for name in (sys.argv[1:] or SRC):
    src = SRC[name]; d = OUT / name; d.mkdir(parents=True, exist_ok=True)
    dst = d / f'{name}_0.db3'
    if dst.exists() and dst.stat().st_size == src.stat().st_size: print('exists', dst)
    else: shutil.copy2(src, dst); print('copied', src, '->', dst)
    (d / 'metadata.yaml').write_text(meta(dst, dst.name))
