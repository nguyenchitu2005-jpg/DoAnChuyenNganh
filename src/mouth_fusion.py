"""So các cách gộp mặt b1_dfd + mô hình miệng ở mức video (như demo), ngưỡng chọn trên FF++ val c23 + c40:
  A  (mặt gốc+lật)/2 và miệng gốc, trung bình            ← demo hiện tại
  B  như A nhưng miệng cũng chấm gốc + lật
  C  như B, trọng số mặt w chọn trên val (AUC val trung bình c23/c40, lưới 0,2–0,8)
Xác suất miệng từng khung lưu ở <run>/frame_probs{,_flip}_<tập>_<nén>.npz (cần GPU lần đầu).
Chạy: python src/mouth_fusion.py runs/mouth_even [runs/mouth_aug ...] → <run>/fusion_variants.csv
"""
import os
import sys

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

import mouth_model as mm
from frame_ci import SPLIT
from tta_median import load

WEIGHTS = np.round(np.arange(0.2, 0.81, 0.1), 1)


def mouth_frames(run, model, name, comp, csv, root, extra, flip):
    """Xác suất giả từng khung của mô hình miệng (gốc hoặc lật), tính một lần rồi lưu .npz."""
    path = f'{run}/frame_probs{"_flip" if flip else ""}_{SPLIT[name]}_{comp}.npz'
    if not os.path.isfile(path):
        rows = mm.load_rows(csv, root, mm.landmarks(extra))
        ps = []
        for x, _ in tqdm(DataLoader(mm.Mouths(rows, False), mm.BS * 2, num_workers=4),
                         desc=f'{run} {name} {comp}{" lật" if flip else ""}'):
            x = torch.flip(x, dims=[3]) if flip else x
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                ps.append(torch.sigmoid(model(x.cuda()).float()[:, 0]).cpu().numpy())
        np.savez(path, p=np.concatenate(ps), y=np.array([r[4] for r in rows]), v=np.array([r[5] for r in rows]))
    return np.load(path)['p']


def video_table(run):
    """Bảng mức video cho mọi tập đánh giá: cột 'mặt', 'miệng', 'miệng_tta' (gốc + lật) và nhãn y."""
    mm.set_pad(torch.load(f'{run}/best.pt', map_location='cpu', weights_only=False).get('pad', 1.6))
    model = None
    out = {}
    for name, comp, csv, root, extra, sp in mm.EVAL:
        p0, y, v = load(mm.B1, sp, comp, False)
        p1, _, _ = load(mm.B1, sp, comp, True)
        ms = []
        for flip in (False, True):
            path = f'{run}/frame_probs{"_flip" if flip else ""}_{SPLIT[name]}_{comp}.npz'
            if model is None and not os.path.isfile(path):
                model = timm.create_model('efficientnet_b0', num_classes=1).cuda().eval()
                model.load_state_dict(torch.load(f'{run}/best.pt', weights_only=False)['model'])
            ms.append(mouth_frames(run, model, name, comp, csv, root, extra, flip))
        assert len(ms[0]) == len(p0), (name, comp)
        df = pd.DataFrame({'mặt': (p0 + p1) / 2, 'miệng': ms[0], 'miệng_tta': (ms[0] + ms[1]) / 2, 'y': y, 'v': v})
        out[(name, comp)] = df.groupby('v').agg(**{c: (c, 'mean') for c in ('mặt', 'miệng', 'miệng_tta')},
                                                y=('y', 'first'))
    return out


def main():
    """So các cách gộp A/B/C cho từng run miệng, ghi <run>/fusion_variants.csv."""
    for run in sys.argv[1:]:
        sets = video_table(run)
        val = [sets[('FF++ val', c)] for c in ('c23', 'c40')]
        w = max(WEIGHTS, key=lambda w: np.mean([roc_auc_score(s.y, w * s['mặt'] + (1 - w) * s['miệng_tta'])
                                                for s in val]))
        variants = {'A (demo hiện tại)': lambda s: (s['mặt'] + s['miệng']) / 2,
                    'B (+ lật miệng)': lambda s: (s['mặt'] + s['miệng_tta']) / 2,
                    f'C (+ lật miệng, w mặt = {w})': lambda s: w * s['mặt'] + (1 - w) * s['miệng_tta']}
        rows = []
        for vname, f in variants.items():
            vv = pd.concat(val)
            t = mm.best_threshold(vv.y.to_numpy(), f(vv).to_numpy())
            for (name, comp), s in sets.items():
                if name == 'FF++ val':
                    continue
                r = mm.scores(s.y.to_numpy(), f(s).to_numpy(), s.index.str.split('/').str[0].to_numpy(), t)
                rows.append({'cách gộp': vname, 'ngưỡng': t, 'tập': f'{name} {comp}', **r})
        df = pd.DataFrame(rows)
        df.to_csv(f'{run}/fusion_variants.csv', index=False, encoding='utf-8-sig')
        pd.set_option('display.width', 250)
        print(f'===== {run}')
        print(df.pivot(index='tập', columns='cách gộp', values='acc cân bằng').round(3).to_string())
        print(df.pivot(index='tập', columns='cách gộp', values='AUC').round(3).to_string())
        nt = df.dropna(subset=['AUC NT'])
        print(nt[['cách gộp', 'tập', 'AUC NT', 'bắt NT']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
