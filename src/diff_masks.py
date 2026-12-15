"""Mask chênh lệch cho ảnh giả FF++: pixel thực sự bị đổi so với video gốc cùng khung, thay cho
mask của FF++ (với Face2Face/NeuralTextures là hình render mô hình 3D, phủ cả mặt dù chỉ miệng bị sửa).

Mỗi khung: d = max_kênh |giả - gốc| (video c23, cùng chỉ số khung), làm mờ Gauss, cắt đúng khung mặt
(boxes.json) về 224, d > ngưỡng, chỉ giữ trong mask cũ nới 15 px (ngoài mặt chỉ là nhiễu nén),
mở/đóng hình thái để bỏ đốm. Lưu 0/255 ở <root>/manipulated_sequences/<kiểu>/masks_diff/ của cả
data/clips_dfd và data/clips_dfd_c40 (c40 dùng chung khung cắt và mask với c23).
DFD giữ mask cũ: video giả DFD không khớp từng khung với video gốc.
Index mới: data/index_bd{,_c40}/ (như index_b, cột mask của FF++ trỏ sang masks_diff).

python src/diff_masks.py --stats 20      # đo nhiễu nén để chọn ngưỡng, ảnh kiểm tra
python src/diff_masks.py                 # tạo toàn bộ mask + index
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from preprocess import cut_square, read_frames

FF = 'data/FaceForensics'
ROOTS = ['data/clips_dfd', 'data/clips_dfd_c40']
METHODS = ['Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
# trên d đã làm mờ (0-255), chọn bằng --stats: nhiễu nén ngoài mặt p99 ≈ 6–8 ở mọi kiểu, còn độ chênh trong mặt
# của Face2Face / NeuralTextures nhỏ (trung vị 7 / 5) nên ngưỡng 12 cũ chỉ giữ 26% / 16% vùng (lần 1, 24/11)
THRESHOLD = {'Deepfakes': 12, 'Face2Face': 9, 'FaceSwap': 10, 'NeuralTextures': 9}
# lần 2 (2/12): ngưỡng theo kiểu + SMOOTH + lấp lỗ → thư mục / index mới; lần 1 (ngưỡng 12) ở masks_diff, index_bd (b1_diff)
MASK_DIR, INDEX_OUT = 'masks_diff2', 'data/index_bd2'
SMOOTH = 4          # σ làm mờ thêm ở ảnh 224 trước khi so ngưỡng: vùng liền mạch, bỏ đốm nhiễu nén trên da (2/12)
BLUR = 7
GROW = 15           # px ở ảnh 224
K3, K11 = np.ones((3, 3), np.uint8), np.ones((11, 11), np.uint8)


def videos():
    """Danh sách (phương pháp, tên video) của mọi video FF++ giả cần làm mask."""
    return [(m, os.path.basename(d)) for m in METHODS
            for d in sorted(glob.glob(f'{ROOTS[0]}/manipulated_sequences/{m}/frames/*'))]


def diff_maps(method, vid):
    """{tên ảnh: (d 224 float32, mask cũ 0/1)} cho các khung đã cắt của video."""
    folder = f'{ROOTS[0]}/manipulated_sequences/{method}'
    with open(f'{folder}/frames/{vid}/boxes.json', encoding='utf-8') as f:
        boxes = json.load(f)
    wanted = {int(name[:-4]) for name in boxes}
    fake, _, idx, _ = read_frames(f'{FF}/manipulated_sequences/{method}/c23/videos/{vid}.mp4', None, 0, wanted)
    real, _, idx_r, _ = read_frames(f'{FF}/original_sequences/youtube/c23/videos/{vid.split("_")[0]}.mp4',
                                    None, 0, wanted)
    real = dict(zip(idx_r, real))
    out = {}
    for i, f in zip(idx, fake):
        name = f'{i:04d}.png'
        if i not in real:   # video giả dài hơn video gốc (vài video Face2Face): giữ mask cũ
            continue
        # Face2Face/NeuralTextures cắt khung hình về bội số 16 quanh tâm (720 → 704): cắt giữa video gốc
        (h, w), (hr, wr) = f.shape[:2], real[i].shape[:2]
        r = real[i][(hr - h) // 2:(hr - h) // 2 + h, (wr - w) // 2:(wr - w) // 2 + w]
        if r.shape != f.shape:
            continue
        d = np.abs(f.astype(np.int16) - r.astype(np.int16)).max(2).astype(np.float32)
        d = cv2.GaussianBlur(d, (BLUR, BLUR), 0)
        old = cv2.imread(f'{folder}/masks/{vid}/{name}', cv2.IMREAD_GRAYSCALE) > 127
        out[name] = (cut_square(d, boxes[name], 224, cv2.INTER_AREA), old)
    return out


def fill_holes(m):
    """Lấp lỗ bên trong vùng (vùng nền không chạm viền ảnh)."""
    ff = np.pad(m, 1).copy()
    cv2.floodFill(ff, None, (0, 0), 2)
    return np.where(ff[1:-1, 1:-1] == 2, 0, 1).astype(np.uint8)


def make_mask(d, old, method):
    """Mask mới từ bản đồ chênh lệch `d`: làm mờ, lấy ngưỡng theo phương pháp, chỉ giữ phần gần
    mask cũ `old`, rồi mở/đóng hình thái học và lấp lỗ."""
    near = cv2.dilate(old.astype(np.uint8), np.ones((2 * GROW + 1,) * 2, np.uint8)) > 0
    m = ((cv2.GaussianBlur(d, (0, 0), SMOOTH) > THRESHOLD[method]) & near).astype(np.uint8)
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K11)
    return fill_holes(m) & near


def work(args):
    """Tạo và ghi mask chênh lệch cho mọi khung của một video (chạy trong Pool).
    Trả về (phương pháp, video, {khung: (diện tích mới, cũ)}, lỗi hoặc None)."""
    method, vid = args
    try:
        maps = diff_maps(method, vid)
    except Exception as e:   # video lỗi: giữ mask cũ (index trỏ về masks)
        return method, vid, {}, repr(e)
    area = {}
    for name, (d, old) in maps.items():
        m = make_mask(d, old, method)
        for root in ROOTS:
            out = f'{root}/manipulated_sequences/{method}/{MASK_DIR}/{vid}'
            os.makedirs(out, exist_ok=True)
            cv2.imwrite(f'{out}/{name}', m * 255)
        area[name] = (float(m.mean()), float(old.mean()))
    return method, vid, area, None


def stats(n):
    """Nhiễu nén (d ngoài mask cũ nới rộng) và phân bố d trong mask, n video mỗi kiểu; ảnh kiểm tra."""
    rng = np.random.default_rng(0)
    all_v = videos()
    rows, tiles = [], []
    for m in METHODS:
        vs = [v for mm, v in all_v if mm == m]
        for vid in rng.choice(vs, n, replace=False):
            maps = diff_maps(m, vid)
            for k, (name, (d, old)) in enumerate(maps.items()):
                near = cv2.dilate(old.astype(np.uint8), np.ones((2 * GROW + 1,) * 2, np.uint8)) > 0
                rows.append({'kiểu': m, 'nhiễu p99': np.percentile(d[~near], 99) if (~near).any() else np.nan,
                             'trong mask p50': np.percentile(d[old], 50), 'trong mask p90': np.percentile(d[old], 90),
                             'mask mới / mask cũ': make_mask(d, old, m).sum() / max(old.sum(), 1)})
                if k == 0 and len(tiles) < 4 * (METHODS.index(m) + 1):   # 4 ảnh mỗi kiểu
                    folder = f'{ROOTS[0]}/manipulated_sequences/{m}'
                    img = cv2.imread(f'{folder}/frames/{vid}/{name}')
                    new = make_mask(d, old, m).astype(bool)
                    a, b = img.copy(), img.copy()
                    a[old] = (0.5 * a[old] + [0, 0, 110]).astype(np.uint8)
                    b[new] = (0.5 * b[new] + [0, 0, 110]).astype(np.uint8)
                    heat = cv2.applyColorMap(np.clip(d * 6, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
                    tiles.append(np.hstack([img, a, heat, b]))
    df = pd.DataFrame(rows)
    print(df.groupby('kiểu').median().round(2).to_string())
    cv2.imwrite('runs/diff_masks_check.jpg', np.vstack(tiles))
    print('ảnh kiểm tra (ảnh | mask cũ | độ chênh | mask mới): runs/diff_masks_check.jpg')


def build_index(done):
    """Chép index data/index_b* sang INDEX_OUT, đổi cột mask sang mask chênh lệch cho khung có trong `done`."""
    for suffix in ('', '_c40'):
        os.makedirs(f'{INDEX_OUT}{suffix}', exist_ok=True)
        for f in glob.glob(f'data/index_b{suffix}/*.csv'):
            df = pd.read_csv(f, dtype=str, keep_default_na=False)
            if 'mask' in df.columns:
                new = df['mask'].str.replace('/masks/', f'/{MASK_DIR}/', regex=False)
                ok = df['mask'].isin(done) & df.method.isin(METHODS)
                df.loc[ok, 'mask'] = new[ok]
                print(f, f'{ok.sum()} / {(df.method.isin(METHODS)).sum()} khung FF++ giả dùng mask chênh lệch')
            df.to_csv(f'{INDEX_OUT}{suffix}/{os.path.basename(f)}', index=False)


def main():
    """Tạo mask chênh lệch cho các video chưa xong (song song), in diện tích mask mới/cũ, rồi ghi index."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--stats', type=int, help='chỉ đo trên n video mỗi kiểu')
    ap.add_argument('--workers', type=int, default=6)
    args = ap.parse_args()
    if args.stats:
        return stats(args.stats)
    # chạy lại: bỏ qua video đã đủ mask (masks_diff có đủ số khung như boxes.json)
    todo = [(m, v) for m, v in videos() if len(glob.glob(
        f'{ROOTS[1]}/manipulated_sequences/{m}/{MASK_DIR}/{v}/*.png')) < len(json.load(open(
            f'{ROOTS[0]}/manipulated_sequences/{m}/frames/{v}/boxes.json', encoding='utf-8')))]
    ratio, errors = [], []
    with Pool(args.workers) as pool:
        for method, vid, area, err in tqdm(pool.imap_unordered(work, todo), total=len(todo)):
            if err:
                errors.append((method, vid, err))
            ratio += [(method, a_new, a_old) for a_new, a_old in area.values()]
    print(len(todo), 'video xử lý;', len(errors), 'video lỗi (giữ mask cũ):', errors[:5])
    if ratio:
        r = pd.DataFrame(ratio, columns=['kiểu', 'mới', 'cũ'])
        print((r.groupby('kiểu').mean() * 100).round(1).rename(columns=lambda c: f'diện tích mask {c} (%)').to_string())
    # ghi index theo file có trên đĩa ở cả hai thư mục c23 / c40
    done = {p.replace('\\', '/').split(ROOTS[1] + '/', 1)[1].replace(f'/{MASK_DIR}/', '/masks/')
            for p in glob.glob(f'{ROOTS[1]}/manipulated_sequences/*/{MASK_DIR}/*/*.png')
            if os.path.isfile(p.replace(ROOTS[1], ROOTS[0], 1))}
    build_index(done)


if __name__ == '__main__':
    main()
