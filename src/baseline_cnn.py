"""Baseline chuẩn EfficientNet-B4 (phân loại ảnh mặt, ImageNet) train trên ĐÚNG dữ liệu của b1_dfd, để so
cùng điều kiện với b1_dfd và cách 1 (các bài báo chỉ công bố AUC, điều kiện khác nhóm).

Giống b1_dfd: ảnh mặt 224 data/clips_dfd{,_c40}, data/index_b{,_c40}/train.csv (FF++ + 14 diễn viên DFD,
trộn c23 + c40), tăng cường dataset.train_transform, lấy mẫu 50 % thật / 50 % giả, 115 123 mẫu mỗi epoch,
batch 16, OneCycleLR. Khác: mạng (EfficientNet-B4 thay Swin-T + UperNet), không có mask, 10 epoch thay 30
(b1_dfd tốt nhất ở epoch 15/30); chọn epoch theo AUC video val (trung bình c23 / c40) như mô hình miệng.
Chấm: xác suất từng khung (ảnh gốc) cho các tập trong mouth_model.EVAL → <run>/frame_probs_<tập>_<nén>.npz,
rồi bảng mức khung + video, ngưỡng chọn trên FF++ val cho MỌI mô hình, khoảng tin cậy bootstrap (frame_ci).
Chạy: python src/baseline_cnn.py → runs/effb4/{best.pt, compare.csv}
"""
import os

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

import mouth_model as mm
from dataset import eval_transform, train_transform
from frame_ci import SPLIT, boot
from tta_median import load

OUT, ARCH, SIZE, BS = 'runs/effb4', 'efficientnet_b4', 224, 16
EPOCHS, SAMPLES, LR = 10, 115123, 2e-4


class Faces(Dataset):
    """Ảnh mặt theo file index: trả về (ảnh đã biến đổi, nhãn thật/giả); giữ thêm nhãn và tên video."""
    def __init__(self, csv, root, tf):
        df = pd.read_csv(csv, dtype={'video': str})
        self.paths = [os.path.join(root, f) for f in df.frame]
        self.y = df.label.to_numpy()
        self.v = (df.method + '/' + df.video).to_numpy()
        self.tf = tf

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(self.paths[i]), cv2.COLOR_BGR2RGB)
        return self.tf(image=img)['image'], float(self.y[i])


@torch.no_grad()
def probs(model, ds):
    """Xác suất giả từng ảnh của tập `ds` (fp16 trên GPU)."""
    out = []
    for x, _ in tqdm(DataLoader(ds, 64, num_workers=4), leave=False):
        with torch.autocast('cuda', dtype=torch.float16):
            out.append(torch.sigmoid(model(x.cuda()).float()[:, 0]).cpu().numpy())
    return np.concatenate(out)


def video_auc(p, ds):
    """AUC mức video: xác suất video = trung bình các khung."""
    g = pd.DataFrame({'p': p, 'y': ds.y, 'v': ds.v}).groupby('v')
    return roc_auc_score(g.y.first(), g.p.mean())


def train():
    """Train EfficientNet-B4 trên FF++/DFD c23+c40 (lấy mẫu cân bằng thật/giả), lưu best.pt theo AUC video val."""
    tr = [Faces(f'data/index_b{s}/train.csv', f'data/clips_dfd{s}', train_transform(SIZE)) for s in ('', '_c40')]
    val = [Faces(f'data/index_b{s}/val.csv', f'data/clips_dfd{s}', eval_transform(SIZE)) for s in ('', '_c40')]
    ds = torch.utils.data.ConcatDataset(tr)
    y = np.concatenate([d.y for d in tr])
    w = np.where(y == 1, 0.5 / y.sum(), 0.5 / (y == 0).sum())
    dl = DataLoader(ds, BS, sampler=WeightedRandomSampler(w, SAMPLES, generator=torch.Generator().manual_seed(0)),
                    num_workers=6, drop_last=True, persistent_workers=True)
    print(len(ds), 'khung train,', sum(map(len, val)), 'khung val', flush=True)
    model = timm.create_model(ARCH, pretrained=True, num_classes=1).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * len(dl), pct_start=0.05)
    scaler, best = torch.amp.GradScaler(), -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, t in tqdm(dl, desc=f'epoch {epoch}', leave=False):
            with torch.autocast('cuda', dtype=torch.float16):
                loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x.cuda())[:, 0].float(), t.float().cuda())
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        model.eval()
        score = np.mean([video_auc(probs(model, d), d) for d in val])
        print(f'epoch {epoch}: loss {loss.item():.3f}, AUC video val (trung bình c23/c40) {score:.4f}', flush=True)
        if score > best:
            best = score
            torch.save({'model': model.state_dict(), 'epoch': epoch}, f'{OUT}/best.pt')


def main():
    """Train (nếu chưa có best.pt), chấm mọi tập đánh giá, rồi so sánh với b1_dfd và cách 1 bằng bootstrap."""
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(0)
    if not os.path.isfile(f'{OUT}/best.pt'):
        train()
    ck = torch.load(f'{OUT}/best.pt', weights_only=False)
    print('epoch tốt nhất:', ck['epoch'], flush=True)
    model = timm.create_model(ARCH, pretrained=False, num_classes=1).cuda().eval()
    model.load_state_dict(ck['model'])

    sets = {}
    for name, comp, csv, root, _, sp in mm.EVAL:
        ds = Faces(csv, root, eval_transform(SIZE))
        path = f'{OUT}/frame_probs_{SPLIT[name]}_{comp}.npz'
        if not os.path.isfile(path):
            np.savez(path, p=probs(model, ds))
        p0, y, v = load(mm.B1, sp, comp, False)
        p1, _, _ = load(mm.B1, sp, comp, True)
        mouth = np.load(f'runs/mouth_even/frame_probs_{SPLIT[name]}_{comp}.npz')['p']
        eff = np.load(path)['p']
        # cùng file index, cùng thứ tự: ghép từng khung được
        assert len(eff) == len(p0) == len(mouth) and (ds.v == v).all() and (ds.y == y).all(), (name, comp)
        sets[(name, comp)] = {'EfficientNet-B4 (baseline)': eff, 'b1_dfd': p0,
                              'cách 1 (demo)': ((p0 + p1) / 2 + mouth) / 2, 'y': y, 'v': v}

    rng = np.random.default_rng(0)
    rows = []
    models = [k for k in sets[('FF++ val', 'c23')] if k not in ('y', 'v')]
    for mdl in models:
        val = [sets[('FF++ val', c)] for c in ('c23', 'c40')]
        yv = np.concatenate([s['y'] for s in val])
        thr = {'khung': mm.best_threshold(yv, np.concatenate([s[mdl] for s in val]))}
        vid = pd.concat([pd.DataFrame({'p': s[mdl], 'y': s['y'], 'v': s['v']}).groupby('v').agg(
            p=('p', 'mean'), y=('y', 'first')) for s in val])
        thr['video'] = mm.best_threshold(vid.y.to_numpy(), vid.p.to_numpy())
        for (name, comp), s in sets.items():
            if name == 'FF++ val':
                continue
            for level, t in thr.items():
                res, nv, nf = boot(s[mdl], s['y'], s['v'], t, level, rng)
                rows.append({'mô hình': mdl, 'tập': f'{name} {comp}', 'mức': level, 'ngưỡng (val)': round(t, 3),
                             **{m: r[0] for m, r in res.items()},
                             **{f'{m} CI': f'{r[1]:.3f}–{r[2]:.3f}' for m, r in res.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/compare.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 300)
    for level in ('khung', 'video'):
        d = df[df['mức'] == level]
        print(f'\n=== mức {level}: AUC [CI] | acc cân bằng | đúng thật | bắt giả (ngưỡng chọn trên FF++ val)')
        for _, r in d.iterrows():
            print(f"{r['tập']:<15} {r['mô hình']:<27} AUC {r['AUC']:.3f} [{r['AUC CI']}]  cb {100 * r['acc cân bằng']:.1f}"
                  f"  thật {100 * r['đúng thật']:.1f}  giả {100 * r['bắt giả']:.1f}  acc {100 * r['acc']:.1f}")


if __name__ == '__main__':
    main()
