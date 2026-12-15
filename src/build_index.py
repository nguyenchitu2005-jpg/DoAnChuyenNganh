"""Lập danh sách cặp frame/mask từ ảnh mặt đã cắt (src/preprocess.py), chia theo split chính thức của FF++.

Chạy: python src/build_index.py
Bản c40: python src/build_index.py --root data/faces_c40 --out data/index_c40 --compression c40
Kết quả: data/index/{train,val,test,dfd}.csv, mỗi dòng là một frame:
    frame, mask (rỗng với frame thật), method, video, label (0 thật, 1 giả),
    compression, bbox ("x,y,cạnh": khung cắt vuông trên frame gốc, từ boxes.json)
Đường dẫn trong CSV là đường dẫn tương đối so với thư mục dữ liệu. Nhãn đa lớp là
chỉ số của method trong dataset.METHODS (0 original, 1 Deepfakes, ..., 4 NeuralTextures).
Frame giả có mask trống bị bỏ: mask chính thức của vài video FF++ nằm lệch khỏi
khuôn mặt (ví dụ Face2Face 115_939, mask nằm trên phông nền), giữ lại sẽ dạy mô hình
rằng mặt giả không có vùng giả.
"""
import argparse
import csv
import json
import os

import cv2

FF_FAKE = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
FIELDS = ['frame', 'mask', 'method', 'video', 'label', 'compression', 'bbox']


def video_rows(root, seq, method, video, label, compression):
    """Mọi frame của một video; frame giả kèm mask cùng tên, bỏ frame giả không có mask
    hoặc mask trống. Trả về (các dòng, số frame bị bỏ)."""
    base = seq
    frame_dir = os.path.join(root, base, 'frames', video)
    if not os.path.isdir(frame_dir):
        return [], 0
    with open(os.path.join(frame_dir, 'boxes.json'), encoding='utf-8') as f:
        boxes = json.load(f)
    rows, missing = [], 0
    for name in sorted(f for f in os.listdir(frame_dir) if f.endswith('.png')):
        mask = ''
        if label:
            mask = '{}/masks/{}/{}'.format(base, video, name)
            m = cv2.imread(os.path.join(root, mask), cv2.IMREAD_GRAYSCALE)
            if m is None or not m.any():
                missing += 1
                continue
        rows.append({'frame': '{}/frames/{}/{}'.format(base, video, name),
                     'mask': mask, 'method': method, 'video': video,
                     'label': label, 'compression': compression,
                     'bbox': ','.join(map(str, boxes[name]))})
    return rows, missing


def ff_split_rows(root, pairs, compression):
    """Dòng index của một split FF++: video gốc của mỗi cặp và 4 video giả hai chiều.
    Trả về (dòng, số ảnh giả thiếu mask, danh sách video không có)."""
    rows, missing, absent = [], 0, []
    for a, b in pairs:
        videos = [('original_sequences/youtube', 'original', v, 0)
                  for v in (a, b)]
        videos += [('manipulated_sequences/' + m, m, v, 1)
                   for m in FF_FAKE for v in (a + '_' + b, b + '_' + a)]
        for seq, method, video, label in videos:
            r, miss = video_rows(root, seq, method, video, label, compression)
            if not r:
                absent.append(method + '/' + video)
            rows += r
            missing += miss
    return rows, missing, absent


def dfd_rows(root, compression):
    """Dòng index của toàn bộ DFD (video giả DeepFakeDetection và video thật actors)."""
    rows, missing, absent = [], 0, []
    for seq, method, label in [
            ('manipulated_sequences/DeepFakeDetection', 'DFD', 1),
            ('original_sequences/actors', 'actors', 0)]:
        frame_root = os.path.join(root, seq, 'frames')
        for video in sorted(os.listdir(frame_root)):
            r, miss = video_rows(root, seq, method, video, label, compression)
            if not r:
                absent.append(method + '/' + video)
            rows += r
            missing += miss
    return rows, missing, absent


def write_csv(path, rows):
    """Ghi các dòng index ra file CSV với cột FIELDS."""
    with open(path, 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)


def summarize(name, rows, missing, absent):
    """In số ảnh, số video theo phương pháp, số ảnh thiếu mask và video vắng mặt của một split."""
    counts = {}
    for r in rows:
        c = counts.setdefault(r['method'], [set(), 0])
        c[0].add(r['video'])
        c[1] += 1
    real = sum(1 for r in rows if not r['label'])
    print('{}: {} frames ({} real, {} fake), {} fake frames with missing/empty mask skipped, '
          '{} videos absent'.format(name, len(rows), real, len(rows) - real,
                                    missing, len(absent)))
    for m, (videos, n) in counts.items():
        print('    {:<15} {:>5} videos {:>7} frames'.format(m, len(videos), n))
    if absent:
        print('    absent: ' + ', '.join(absent))


def main():
    """Tạo train/val/test.csv (FF++) và dfd.csv từ thư mục ảnh mặt đã tiền xử lý."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--root', default='data/faces')
    parser.add_argument('--splits', default='data/splits')
    parser.add_argument('--out', default='data/index')
    parser.add_argument('--compression', default='c23', choices=['c23', 'c40'],
                        help='Mức nén của ảnh trong --root, ghi vào cột compression.')
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for split in ('train', 'val', 'test'):
        with open(os.path.join(args.splits, split + '.json')) as f:
            pairs = json.load(f)
        rows, missing, absent = ff_split_rows(args.root, pairs, args.compression)
        write_csv(os.path.join(args.out, split + '.csv'), rows)
        summarize(split, rows, missing, absent)

    if not os.path.isdir(os.path.join(args.root, 'manipulated_sequences', 'DeepFakeDetection')):
        return   # thư mục chỉ có FF++ (vd data/clips_ff)
    rows, missing, absent = dfd_rows(args.root, args.compression)
    write_csv(os.path.join(args.out, 'dfd.csv'), rows)
    summarize('dfd', rows, missing, absent)


if __name__ == '__main__':
    main()
