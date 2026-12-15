"""Mô hình miệng theo thời gian: đọc 8 ảnh miệng liên tiếp (một đoạn của data/clips_dfd) thay vì
1 ảnh, để bắt nhấp nháy / méo giật của môi, răng giữa các khung (NeuralTextures, Face2Face).

Kiến trúc: EfficientNet-B0 của runs/mouth (mô hình miệng từng khung, khởi tạo) → véc-tơ 1280 mỗi
khung → chiếu 256 + vị trí → Transformer 2 lớp trên 8 token → trung bình → logit thời gian.
logit đoạn = trung bình logit từng khung (đầu cũ của runs/mouth) + logit thời gian; lớp cuối của
nhánh thời gian khởi tạo 0 nên lúc đầu mô hình đúng bằng runs/mouth, train cả mạng (đầu-cuối).
Dữ liệu, cách lấy mẫu (50% thật / 50% giả), chọn epoch (AUC video val FF++ c23/c40) như mouth_model.
Video = trung bình xác suất các đoạn. Chấm cuối như mouth_model: so miệng từng khung, miệng thời
gian và gộp mỗi loại với b1_dfd (mặt: gốc + lật, như demo), ngưỡng chọn trên FF++ val.

python src/mouth_temporal.py --samples 256 --epochs 1 --name mouth_t_smoke   # chạy thử
python src/mouth_temporal.py                       → runs/mouth_t/{best.pt,result.csv}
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
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

import mouth_model as mm
from dataset import MEAN, STD
from preprocess import cut_square

T, CLIP_BS = 8, 8   # 8 đoạn × 8 khung = 64 ảnh mỗi batch, như BS của mouth_model


def make_clips(rows):
    """Gom các dòng của load_rows thành đoạn ≤ T khung liên tiếp cùng video (khung cách nhau > T
    là sang đoạn khác: các đoạn của clips_dfd cách nhau hàng chục khung)."""
    by_vid = {}
    for r in rows:
        by_vid.setdefault(r[5], []).append((int(os.path.basename(r[0])[:-4]), r))
    clips = []
    for items in by_vid.values():
        items.sort(key=lambda t: t[0])
        cur, prev = [], None
        for i, r in items:
            if cur and (i - prev > T or len(cur) == T):
                clips.append(cur)
                cur = []
            cur.append(r)
            prev = i
        clips.append(cur)
    return clips


class MouthClips(Dataset):
    """Đoạn T ảnh miệng liên tiếp; cùng một phép tăng cường cho mọi khung. Trả về (T×3×H×W, nhãn)."""
    def __init__(self, clips, train):
        self.clips = clips
        aug = [A.HorizontalFlip(), A.RandomBrightnessContrast(0.1, 0.1)] if train else []
        # cùng một phép biến đổi cho cả 8 khung (image, image1..image7), để không tạo nhấp nháy giả
        self.tf = A.Compose(aug + [A.Normalize(MEAN, STD), ToTensorV2()],
                            additional_targets={f'image{k}': 'image' for k in range(1, T)})

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        clip = self.clips[i]
        clip = clip + [clip[-1]] * (T - len(clip))   # đoạn thiếu khung (≈1% DFD): lặp khung cuối
        imgs = {('image' + (str(k) if k else '')): cut_square(
                    cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB), (x, y, s), mm.SIZE, cv2.INTER_CUBIC)
                for k, (path, x, y, s, _, _) in enumerate(clip)}
        out = self.tf(**imgs)
        return torch.stack([out['image' + (str(k) if k else '')] for k in range(T)]), float(clip[0][4])


class MouthTemporal(nn.Module):
    """EfficientNet-B0 từng khung + Transformer 2 lớp trên T khung (xem mô tả module)."""
    def __init__(self, init='runs/mouth/best.pt'):
        super().__init__()
        self.cnn = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1)
        if init:
            self.cnn.load_state_dict(torch.load(init, map_location='cpu', weights_only=False)['model'])
        self.proj = nn.Linear(self.cnn.num_features, 256)
        self.pos = nn.Parameter(torch.zeros(1, T, 256))
        self.temporal = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(256, 4, 512, dropout=0.1, batch_first=True), 2)
        self.out = nn.Linear(256, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):                       # x: (B, T, 3, H, W)
        """Logit đoạn = trung bình logit từng khung + logit của nhánh thời gian."""
        b = x.shape[0]
        f = self.cnn.forward_head(self.cnn.forward_features(x.flatten(0, 1)), pre_logits=True)
        frame_logit = self.cnn.classifier(f).view(b, T).mean(1)
        h = self.temporal(self.proj(f).view(b, T, -1) + self.pos)
        return frame_logit + self.out(h.mean(1))[:, 0]


@torch.no_grad()
def predict(model, rows):
    """Xác suất giả mỗi video (trung bình các đoạn) và nhãn, index 'kiểu/video' như mouth_model."""
    clips = make_clips(rows)
    ps = []
    for x, _ in tqdm(DataLoader(MouthClips(clips, False), CLIP_BS * 2, num_workers=4), leave=False):
        with torch.autocast('cuda', dtype=torch.float16):
            ps.append(torch.sigmoid(model(x.cuda()).float()).cpu().numpy())
    df = pd.DataFrame({'p': np.concatenate(ps), 'y': [c[0][4] for c in clips], 'v': [c[0][5] for c in clips]})
    return df.groupby('v').agg(p=('p', 'mean'), y=('y', 'first'))


def train(args, lm):
    """Train mô hình miệng theo thời gian trên các đoạn FF++/DFD c23 + c40, lưu best.pt theo AUC val."""
    clips = sum((make_clips(mm.load_rows(f'data/index_b{s}/train.csv', f'data/clips_dfd{s}', lm))
                 for s in ('', '_c40')), [])
    val = {c: mm.load_rows(f'data/index_b{s}/val.csv', f'data/clips_dfd{s}', lm)
           for c, s in (('c23', ''), ('c40', '_c40'))}
    labels = np.array([c[0][4] for c in clips])
    w = np.where(labels == 1, 0.5 / labels.sum(), 0.5 / (labels == 0).sum())
    sampler = WeightedRandomSampler(w, args.samples // T, generator=torch.Generator().manual_seed(0))
    print(len(clips), 'đoạn train', flush=True)
    model = MouthTemporal().cuda()
    dl = DataLoader(MouthClips(clips, True), CLIP_BS, sampler=sampler, num_workers=4, drop_last=True,
                    persistent_workers=True)
    new = [p for n, p in model.named_parameters() if not n.startswith('cnn.')]
    opt = torch.optim.AdamW([{'params': model.cnn.parameters(), 'lr': args.lr},
                             {'params': new, 'lr': args.lr * 10}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr, args.lr * 10],
                                                total_steps=args.epochs * len(dl), pct_start=0.1)
    scaler, best = torch.amp.GradScaler(), -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in tqdm(dl, desc=f'epoch {epoch}', leave=False):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = nn.functional.binary_cross_entropy_with_logits(model(x.cuda()).float(), y.float().cuda())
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
            torch.save({'model': model.state_dict(), 'epoch': epoch}, f'{args.out}/best.pt')


def face(sp, comp):
    """Xác suất giả mỗi video của b1_dfd như demo: trung bình ảnh gốc và ảnh lật."""
    p0, _, v = mm.face_probs(mm.B1, sp, comp, False)
    p1, _, _ = mm.face_probs(mm.B1, sp, comp, True)
    return pd.DataFrame({'p': (p0 + p1) / 2, 'v': v}).groupby('v').p.mean()


def main():
    """Train (nếu chưa có best.pt) rồi chấm mọi tập đánh giá."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--name', default='mouth_t')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=1e-4, help='lr của EfficientNet; nhánh thời gian ×10')
    ap.add_argument('--samples', type=int, default=115123, help='số khung mỗi epoch (như b1_dfd)')
    args = ap.parse_args()
    args.out = f'runs/{args.name}'
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(0)
    if not os.path.isfile(f'{args.out}/best.pt'):
        train(args, mm.landmarks())
    ck = torch.load(f'{args.out}/best.pt', weights_only=False)
    model = MouthTemporal(init=None).cuda()
    model.load_state_dict(ck['model'])
    model.eval()
    frame_model = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).cuda().eval()
    frame_model.load_state_dict(torch.load('runs/mouth/best.pt', weights_only=False)['model'])
    print('epoch tốt nhất:', ck['epoch'], flush=True)

    sets = []
    for name, comp, csv_path, root, extra, sp in mm.EVAL:
        rows = mm.load_rows(csv_path, root, mm.landmarks(extra))
        m = predict(model, rows).rename(columns={'p': 'miệng thời gian'})
        m['miệng từng khung'] = mm.predict(frame_model, rows).p.reindex(m.index)
        m['mặt'] = face(sp, comp).reindex(m.index)
        assert m.notna().all().all(), f'{name} {comp}: video không khớp giữa các mô hình'
        m['cách 1 (mặt + miệng từng khung)'] = (m['mặt'] + m['miệng từng khung']) / 2
        m['mặt + miệng thời gian'] = (m['mặt'] + m['miệng thời gian']) / 2
        sets.append((name, comp, m))
        print('xong', name, comp, flush=True)
    cols = ['miệng từng khung', 'miệng thời gian', 'cách 1 (mặt + miệng từng khung)', 'mặt + miệng thời gian']
    val = pd.concat([m for n, _, m in sets if n == 'FF++ val'])
    rows = []
    for c in cols:
        t = mm.best_threshold(val.y.to_numpy(), val[c].to_numpy())
        for name, comp, m in sets:
            if name != 'FF++ val':
                meth = m.index.str.split('/').str[0].to_numpy()
                r = mm.scores(m.y.to_numpy(), m[c].to_numpy(), meth, t)
                rows.append({'tập': f'{name} {comp}', 'cách': c, 'ngưỡng val': t,
                             **{k: round(float(v), 3) for k, v in r.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(f'{args.out}/result.csv', index=False)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
