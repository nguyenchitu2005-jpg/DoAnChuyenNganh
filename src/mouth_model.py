"""Mô hình chỉ nhìn vùng miệng (EfficientNet-B0, 128 px), kết hợp với b1_dfd ở cuối (cách 1):
p_video = (p_mặt + p_miệng) / 2, trong đó p_mặt, p_miệng là trung bình xác suất giả các khung.

Vùng miệng: khung MediaPipe (landmarks.csv, src/face_landmarks.py) trên ảnh mặt 224, nới 1,6 lần
thành ô vuông rồi phóng lên 128; khung c40 dùng chung với c23 (cùng khung cắt).
Train: cùng dữ liệu b1_dfd (data/index_b train, c23 + c40: FF++ 4 kiểu giả + DFD 14 diễn viên),
lấy mẫu 50% thật / 50% giả, chọn epoch theo AUC video trên val FF++ (trung bình c23 / c40).
Chấm: FF++ test, DFD test (c23 / c40), Celeb-DF (chỉ thử chéo); so b1_dfd, miệng, gộp.
Bản thử ban đầu (chỉ NeuralTextures với thật): --methods original NeuralTextures --name mouth_pilot
EfficientNet-B4 thay B0: --arch efficientnet_b4 --name mouth_b4
FF++ 32 khung cách đều (data/faces) thay 4 đoạn × 8 khung liên tiếp, cùng val/test:
--name mouth_even --train-landmarks data/index_b_faces_bak/landmarks.csv --train-sets
    data/index_b_faces_bak/train.csv data/faces data/index_b_c40_faces_bak/train.csv data/faces_c40
Chạy: python src/mouth_model.py → runs/mouth/{best.pt,result.csv}
Cách 2 (nhánh miệng trong B1, configs/b1_mouth.yaml):
python src/mouth_model.py --export → data/mouth_boxes.csv (khung miệng mọi ảnh index_b + Celeb-DF)
    và runs/b1_mouth_init/init.pt (b1_dfd + mô hình miệng, khởi tạo cho train.py)
"""
import argparse
import os

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import timm
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from dataset import MEAN, STD
from preprocess import cut_square
from tta_median import load as face_probs

SIZE, PAD, BS = 128, 1.6, 64
B1 = 'runs/b1_dfd/best.pt'
LANDMARKS = ['data/index_clips_ff/landmarks.csv', 'data/index_clips_dfd/landmarks.csv']
# tập chấm: (tên, mức nén, csv, thư mục ảnh, landmarks thêm, tên tập trong cache của b1_dfd)
EVAL = [('FF++ val', 'c23', 'data/index_b/val.csv', 'data/clips_dfd', None, 'val'),
        ('FF++ val', 'c40', 'data/index_b_c40/val.csv', 'data/clips_dfd_c40', None, 'val'),
        ('FF++ test', 'c23', 'data/index_b/test.csv', 'data/clips_dfd', None, 'test'),
        ('FF++ test', 'c40', 'data/index_b_c40/test.csv', 'data/clips_dfd_c40', None, 'test'),
        ('DFD test', 'c23', 'data/index_b/dfd.csv', 'data/clips_dfd', None, 'dfd'),
        ('DFD test', 'c40', 'data/index_b_c40/dfd.csv', 'data/clips_dfd_c40', None, 'dfd'),
        ('Celeb-DF', 'c23', 'data/index_celebdf/celebdf.csv', 'data/clips_celebdf',
         'data/index_celebdf/landmarks.csv', 'celebdf')]   # Celeb-DF chỉ để thử chéo, không train


def set_pad(pad):
    """Độ nới khung miệng; mô hình train với --pad khác 1,6 lưu 'pad' trong checkpoint."""
    global PAD
    PAD = pad


def landmarks(extra=None):
    """Khung miệng (mouth_x1..y2) theo tên khung, gộp từ các file landmarks.csv (và `extra`)."""
    files = LANDMARKS + ([extra] if extra else [])
    lm = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates('frame').set_index('frame')
    return lm[['mouth_x1', 'mouth_y1', 'mouth_x2', 'mouth_y2']]


def load_rows(csv_path, root, lm, methods=None):
    """(đường dẫn ảnh, x, y, cạnh khung miệng, nhãn, 'kiểu/video'). Ảnh c40 có cùng đường dẫn
    tương đối với ảnh c23 nên dùng chung khung. MediaPipe không thấy mặt: dùng khung miệng trung vị.
    shortcut: khung trung vị lệch nếu mặt nghiêng nhiều; ít ảnh (< 1%) nên chấp nhận."""
    df = pd.read_csv(csv_path, dtype={'video': str})
    if methods:
        df = df[df.method.isin(methods)]
    b = lm.reindex(df.frame.values)
    b = b.fillna(lm.median())
    cx, cy = (b.mouth_x1 + b.mouth_x2).values / 2, (b.mouth_y1 + b.mouth_y2).values / 2
    side = PAD * np.maximum(b.mouth_x2 - b.mouth_x1, b.mouth_y2 - b.mouth_y1).values
    return list(zip(root + '/' + df.frame, np.round(cx - side / 2).astype(int),
                    np.round(cy - side / 2).astype(int), np.round(side).astype(int),
                    df.label, df.method + '/' + df.video))


class Mouths(Dataset):
    """Ảnh vùng miệng cắt từ ảnh mặt theo khung trong `rows`; trả về (ảnh 128 × 128, nhãn).
    train: lật + độ sáng; compress: thêm tăng cường kiểu nén mạnh."""
    def __init__(self, rows, train, compress=False):
        self.rows = rows
        aug = [A.HorizontalFlip(), A.RandomBrightnessContrast(0.1, 0.1)] if train else []
        if train and compress:   # giả lập video nén mạnh (c40): mất chi tiết răng, môi
            aug += [A.OneOf([A.ImageCompression(quality_range=(20, 70), p=1),
                             A.Downscale(scale_range=(0.35, 0.7), p=1),
                             A.GaussianBlur(sigma_limit=(0.5, 1.5), p=1)], p=0.5)]
        self.tf = A.Compose(aug + [A.Normalize(MEAN, STD), ToTensorV2()])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        path, x, y, s, label, _ = self.rows[i]
        img = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
        return self.tf(image=cut_square(img, (x, y, s), SIZE, cv2.INTER_CUBIC))['image'], float(label)


@torch.no_grad()
def predict(model, rows):
    """Xác suất giả trung bình mỗi video (index 'kiểu/video') và nhãn."""
    ps = []
    for x, _ in tqdm(DataLoader(Mouths(rows, False), BS * 2, num_workers=4), leave=False):
        with torch.autocast('cuda', dtype=torch.float16):
            ps.append(torch.sigmoid(model(x.cuda()).float()[:, 0]).cpu().numpy())
    df = pd.DataFrame({'p': np.concatenate(ps), 'y': [r[4] for r in rows], 'v': [r[5] for r in rows]})
    return df.groupby('v').agg(p=('p', 'mean'), y=('y', 'first'))


def best_threshold(y, p):
    """Ngưỡng cho acc cân bằng cao nhất (chọn trên val)."""
    ts = np.unique(np.round(p, 3))
    return float(max(ts, key=lambda t: ((p[y == 0] < t).mean() + (p[y == 1] >= t).mean()) / 2))


def scores(y, p, method, t=0.5):
    """AUC, tỉ lệ đúng thật, bắt giả, accuracy cân bằng ở ngưỡng t; thêm AUC/bắt riêng NeuralTextures nếu có."""
    pred = p >= t
    r = {'AUC': roc_auc_score(y, p), 'đúng thật': (~pred[y == 0]).mean(), 'bắt giả': pred[y == 1].mean()}
    r['acc cân bằng'] = (r['đúng thật'] + r['bắt giả']) / 2
    if (method == 'NeuralTextures').any():
        keep = (y == 0) | (method == 'NeuralTextures')
        r['AUC NT'] = roc_auc_score(y[keep], p[keep])
        r['bắt NT'] = pred[method == 'NeuralTextures'].mean()
    return r


def train(args, lm):
    """Train mạng timm trên ảnh miệng (lấy mẫu cân bằng thật/giả), lưu best.pt theo AUC video val."""
    # --train-sets: tập train khác (vd 32 khung cách đều), khung miệng từ --train-landmarks;
    # val giữ nguyên để chọn epoch giống nhau
    lm_train = lm if not args.train_landmarks else pd.read_csv(args.train_landmarks).drop_duplicates(
        'frame').set_index('frame')[lm.columns]
    sets = list(zip(args.train_sets[::2], args.train_sets[1::2])) if args.train_sets else \
        [(f'data/index_b{s}/train.csv', f'data/clips_dfd{s}') for s in ('', '_c40')]
    rows = sum((load_rows(csv, root, lm_train, args.methods) for csv, root in sets), [])
    val = {c: load_rows(f'data/index_b{s}/val.csv', f'data/clips_dfd{s}', lm, args.methods)
           for c, s in (('c23', ''), ('c40', '_c40'))}
    labels = np.array([r[4] for r in rows])
    w = np.where(labels == 1, 0.5 / labels.sum(), 0.5 / (labels == 0).sum())
    sampler = WeightedRandomSampler(w, args.samples, generator=torch.Generator().manual_seed(0))
    print(len(rows), 'khung train,', sum(map(len, val.values())), 'khung val', flush=True)
    model = timm.create_model(args.arch, pretrained=True, num_classes=1).cuda()
    dl = DataLoader(Mouths(rows, True, args.compress), BS, sampler=sampler, num_workers=4, drop_last=True,
                    persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=args.epochs * len(dl), pct_start=0.1)
    scaler, best = torch.amp.GradScaler(), -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in tqdm(dl, desc=f'epoch {epoch}', leave=False):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    model(x.cuda())[:, 0].float(), y.float().cuda())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        score = np.mean([roc_auc_score((v := predict(model, r)).y, v.p) for r in val.values()])
        print(f'epoch {epoch}: loss {loss.item():.3f}, AUC video val (trung bình c23/c40) {score:.4f}', flush=True)
        if score > best:
            best = score
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'methods': args.methods, 'pad': PAD},
                       f'{args.out}/best.pt')


def export():
    """Xuất data/mouth_boxes.csv và checkpoint khởi tạo cách 2 (b1_dfd + nhánh miệng)."""
    lm = landmarks('data/index_celebdf/landmarks.csv')
    rows = sum((load_rows(f, '.', lm) for f in
                [f'data/index_b/{s}.csv' for s in ('train', 'val', 'test', 'dfd', 'dfd_all')]
                + ['data/index_celebdf/celebdf.csv']), [])
    df = pd.DataFrame([(r[0][2:], r[1], r[2], r[3]) for r in rows], columns=['frame', 'x', 'y', 's'])
    df.drop_duplicates('frame').to_csv('data/mouth_boxes.csv', index=False)
    print(len(df.drop_duplicates('frame')), 'khung miệng → data/mouth_boxes.csv')
    state = torch.load(B1, map_location='cpu', weights_only=False)['model']
    mouth = torch.load('runs/mouth/best.pt', map_location='cpu', weights_only=False)['model']
    state.update({'mouth.' + k: v for k, v in mouth.items()})
    os.makedirs('runs/b1_mouth_init', exist_ok=True)
    torch.save({'model': state}, 'runs/b1_mouth_init/init.pt')
    print('runs/b1_mouth_init/init.pt:', len(state), 'tensor')


def main():
    """Train (nếu chưa có best.pt) rồi chấm mọi tập đánh giá; --export chỉ xuất cho cách 2."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--export', action='store_true', help='xuất khung miệng + checkpoint khởi tạo cách 2')
    ap.add_argument('--name', default='mouth')
    ap.add_argument('--methods', nargs='+', help='chỉ train/val các kiểu này (mặc định: tất cả)')
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--arch', default='efficientnet_b0', help='mạng timm cho vùng miệng')
    ap.add_argument('--samples', type=int, default=115123, help='số mẫu mỗi epoch (như b1_dfd)')
    ap.add_argument('--train-sets', nargs='+', help='cặp csv thư_mục_ảnh thay tập train mặc định')
    ap.add_argument('--train-landmarks', help='landmarks.csv cho ảnh của --train-sets')
    ap.add_argument('--compress', action='store_true', help='tăng cường kiểu nén: JPEG / thu nhỏ / làm mờ')
    ap.add_argument('--pad', type=float, default=PAD, help='nới khung miệng MediaPipe (lưu trong checkpoint)')
    args = ap.parse_args()
    set_pad(args.pad)
    if args.export:
        return export()
    args.out = f'runs/{args.name}'
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    if not os.path.isfile(f'{args.out}/best.pt'):
        train(args, landmarks())
    ck = torch.load(f'{args.out}/best.pt', weights_only=False)
    model = timm.create_model(args.arch, pretrained=False, num_classes=1).cuda()
    model.load_state_dict(ck['model'])
    model.eval()
    print('epoch tốt nhất:', ck['epoch'], flush=True)

    sets = []
    for name, comp, csv_path, root, extra, b1_split in EVAL:
        m = predict(model, load_rows(csv_path, root, landmarks(extra)))
        p, _, v = face_probs(B1, b1_split, comp, False)
        face = pd.DataFrame({'p': p, 'v': v}).groupby('v').p.mean()
        m['mặt'] = face.reindex(m.index)
        assert m['mặt'].notna().all(), f'{name} {comp}: video không khớp giữa hai mô hình'
        m['miệng'], m['gộp'] = m.p, (m['mặt'] + m.p) / 2
        sets.append((name, comp, m))
    # ngưỡng mỗi cách chấm: 0,5 và ngưỡng chọn trên FF++ val (c23 + c40 gộp), áp nguyên cho mọi tập test
    val = pd.concat([m for name, _, m in sets if name == 'FF++ val'])
    rows = []
    for who in ('mặt', 'miệng', 'gộp'):
        t = best_threshold(val.y.to_numpy(), val[who].to_numpy())
        for name, comp, m in sets:
            if name == 'FF++ val':
                continue
            y, method = m.y.to_numpy(), m.index.str.split('/').str[0].to_numpy()
            r = {'tập': name, 'nén': comp, 'mô hình': 'b1_dfd (mặt)' if who == 'mặt' else who,
                 'n_video': len(m), **scores(y, m[who].to_numpy(), method)}
            r2 = scores(y, m[who].to_numpy(), method, t)
            r.update({'ngưỡng val': t, 'acc cb (ngưỡng val)': r2['acc cân bằng'],
                      'đúng thật (ngưỡng val)': r2['đúng thật'], 'bắt giả (ngưỡng val)': r2['bắt giả']})
            rows.append(r)
    df = pd.DataFrame(rows).sort_values(['tập', 'nén', 'mô hình'], kind='stable')
    df.to_csv(f'{args.out}/result.csv', index=False)
    pd.set_option('display.width', 250)
    print(df.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
