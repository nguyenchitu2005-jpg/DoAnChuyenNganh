#!/usr/bin/env bash
# Thêm DFD vào data/clips16c (đoạn 16 khung liên tiếp, xem run_clips16c.sh): chỉ 889 video DFD test (14 diễn viên của
# data/index_b/dfd.csv) vì mô hình chỉ train FF++; nguồn là cây hard link data/DFD16src (không tốn thêm ổ).
# Đoạn đặt ở chỗ mặt chính diện như run_dfd_clips.sh (--frontal 0.3). Chạy sau run_clips16c.sh.
# Chạy: bash run_clips16c_dfd.sh   (log: data/clips16c.log)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
S=data/DFD16src; D=data/clips16c; I=data/index_clips16c; G="--groups actors DeepFakeDetection"
exec > >(tee -a data/clips16c.log) 2>&1
echo "=== $(date '+%F %T') DFD bắt đầu"
$PY - <<'EOF'
import os, pandas as pd
src, dst = 'data/FaceForensics', 'data/DFD16src'
d = pd.read_csv('data/index_b/dfd.csv').drop_duplicates('video')
n = 0
for method, video in zip(d.method, d.video):
    group = 'original_sequences/actors' if method == 'actors' else 'manipulated_sequences/DeepFakeDetection'
    subs = ['c23/videos', 'c40/videos'] + ([] if method == 'actors' else ['masks/videos'])
    for sub in subs:
        a, b = f'{src}/{group}/{sub}/{video}.mp4', f'{dst}/{group}/{sub}/{video}.mp4'
        assert os.path.isfile(a), a
        os.makedirs(os.path.dirname(b), exist_ok=True)
        if not os.path.exists(b):
            os.link(a, b); n += 1
print(len(d), 'video DFD test,', n, 'hard link mới')
EOF
$PY src/preprocess.py --src $S --out $D --clip-len 16 --follow-face --frontal 0.3 $G || true   # lỗi GPU: dòng sau chạy bù
$PY src/preprocess.py --src $S --out $D --clip-len 16 --follow-face --frontal 0.3 $G
$PY src/preprocess.py --src $S --compression c40 --out ${D}_c40 --boxes-from $D --workers 4 $G
# index lập lại cả thư mục (train/val/test không đổi, thêm dfd.csv)
$PY src/build_index.py --root $D --out $I
$PY src/build_index.py --root ${D}_c40 --out ${I}_c40 --compression c40
echo "=== $(date '+%F %T') DFD xong"; df -h . | tail -1
