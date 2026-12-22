#!/usr/bin/env bash
# Đoạn 16 khung LIÊN TIẾP cho thử AltFreezing (src/altfreeze.py): 2 đoạn × 16 khung mỗi video (vẫn 32 khung),
# cùng cách cắt với data/clips_ff (khung cắt bám mặt, bỏ khung không thấy mặt).
# Chỉ FF++ (train/val/test) + Celeb-DF (thử chéo); DFD chưa cắt vì ổ D không đủ (~37 GB nếu có DFD, còn 33 GB).
# Chạy: bash run_clips16c.sh   (log: data/clips16c.log; bước đã xong tự bỏ qua)
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/Scripts/python.exe
CLIP="--clip-len 16 --follow-face"
D=data/clips16c; I=data/index_clips16c; G="--groups youtube Deepfakes Face2Face FaceSwap NeuralTextures"
exec > >(tee -a data/clips16c.log) 2>&1
echo "=== $(date '+%F %T') bắt đầu"
$PY src/preprocess.py --out $D $CLIP $G || true   # lỗi GPU: dòng sau chạy bù
$PY src/preprocess.py --out $D $CLIP $G
$PY src/preprocess.py --compression c40 --out ${D}_c40 --boxes-from $D --workers 4 $G
[ -f $I/test.csv ] || $PY src/build_index.py --root $D --out $I
[ -f ${I}_c40/test.csv ] || $PY src/build_index.py --root ${D}_c40 --out ${I}_c40 --compression c40
$PY src/preprocess.py --src data/CelebDF --out ${D}_celebdf $CLIP --groups celebdf
[ -f ${I}_celebdf/celebdf.csv ] || $PY -c "
import sys; sys.path.insert(0, 'src'); import eval_celebdf as e
e.ROOT, e.INDEX = '${D}_celebdf', '${I}_celebdf'; e.build_index()"
echo "=== $(date '+%F %T') xong"; df -h . | tail -1
