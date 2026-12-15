"""Bảng mức khung + mức video, kèm khoảng tin cậy 95% (bootstrap theo video), cho báo cáo.

Mô hình:
- Cách 1 (demo): p = (b1_dfd gốc + lật)/2 trung bình với mô hình miệng runs/mouth_even.
  Ngưỡng mức video 0,684 như demo; ngưỡng mức khung chọn lại trên FF++ val mức khung (cùng cách).
- b1_dfd: đầu phân loại, ảnh không lật, ngưỡng 0,5 (như bảng kết quả).
- b1_mix trên toàn bộ DFD (chưa train DFD): mốc đặt cạnh DeepfakeBench (train FF++, AUC mức khung).
Bootstrap: rút lại video có hoàn lại, riêng nhóm thật và nhóm giả (giữ số video mỗi lớp), lấy mọi khung
của video được rút; 1000 lần, khoảng phân vị 2,5–97,5 %. Khung cùng video tương quan nên không rút theo khung.
Mô hình miệng chấm từng khung một lần rồi lưu runs/mouth_even/frame_probs_<tập>.npz (cần GPU).
Chạy: python src/frame_ci.py → results_frame_ci.csv trong runs/mouth_even/
"""
import os

import numpy as np
import pandas as pd
import timm
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader
from tqdm import tqdm

import mouth_model as mm
from tta_median import load

MOUTH_RUN = 'runs/mouth_even'
VIDEO_THR = 0.684   # src/demo.py FUSION_THR
N_BOOT, SEED = 1000, 0
SPLIT = {'FF++ val': 'val', 'FF++ test': 'test', 'DFD test': 'dfd', 'Celeb-DF': 'celebdf'}


def mouth_frames(model, name, comp, csv, root, extra):
    """Xác suất giả từng khung của mô hình miệng (tính một lần rồi lưu .npz). Trả về (p, y, video)."""
    path = f'{MOUTH_RUN}/frame_probs_{SPLIT[name]}_{comp}.npz'
    if not os.path.isfile(path):
        rows = mm.load_rows(csv, root, mm.landmarks(extra))
        ps = []
        for x, _ in tqdm(DataLoader(mm.Mouths(rows, False), mm.BS * 2, num_workers=4), desc=f'miệng {name} {comp}'):
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                ps.append(torch.sigmoid(model(x.cuda()).float()[:, 0]).cpu().numpy())
        np.savez(path, p=np.concatenate(ps), y=np.array([r[4] for r in rows]), v=np.array([r[5] for r in rows]))
    d = np.load(path)
    return d['p'], d['y'], d['v']


def metrics(p, y, t):
    """AUC, accuracy, accuracy cân bằng, tỉ lệ đúng thật và bắt giả ở ngưỡng t."""
    pred = p >= t
    real, fake = (~pred[y == 0]).mean(), pred[y == 1].mean()
    return {'AUC': roc_auc_score(y, p), 'acc': (pred == y).mean(), 'acc cân bằng': (real + fake) / 2,
            'đúng thật': real, 'bắt giả': fake}


def boot(p, y, v, t, level, rng):
    """Số liệu + khoảng tin cậy; level 'khung' hoặc 'video' (video = trung bình p các khung)."""
    df = pd.DataFrame({'p': p, 'y': y, 'v': v})
    vid = df.groupby('v').agg(p=('p', 'mean'), y=('y', 'first'))
    idx = df.groupby('v').indices   # video → vị trí các khung
    names = {c: vid.index[vid.y == c].to_numpy() for c in (0, 1)}
    point = metrics(*(vid.p.to_numpy(), vid.y.to_numpy()) if level == 'video' else (p, y), t)
    draws = []
    for _ in range(N_BOOT):
        pick = np.concatenate([rng.choice(names[c], len(names[c])) for c in (0, 1)])
        if level == 'video':
            s = vid.loc[pick]
            draws.append(metrics(s.p.to_numpy(), s.y.to_numpy(), t))
        else:
            k = np.concatenate([idx[n] for n in pick])
            draws.append(metrics(p[k], y[k], t))
    d = pd.DataFrame(draws)
    return {m: (point[m], d[m].quantile(.025), d[m].quantile(.975)) for m in point}, len(vid), len(p)


def main():
    """Lập bảng mức khung và mức video kèm CI 95% bootstrap cho cách 1, b1_dfd và b1_mix."""
    model = timm.create_model('efficientnet_b0', num_classes=1).cuda().eval()
    model.load_state_dict(torch.load(f'{MOUTH_RUN}/best.pt', weights_only=False)['model'])
    sets = {}
    for name, comp, csv, root, extra, sp in mm.EVAL:
        mp, my, mv = mouth_frames(model, name, comp, csv, root, extra)
        p0, y, v = load(mm.B1, sp, comp, False)
        p1, _, _ = load(mm.B1, sp, comp, True)
        # hai nguồn đọc cùng file index theo cùng thứ tự: kiểm tra trước khi ghép từng khung
        assert len(mp) == len(p0) and (mv == v).all() and (my == y).all(), (name, comp)
        sets[(name, comp)] = {'cách 1': ((p0 + p1) / 2 + mp) / 2, 'b1_dfd': p0, 'y': y, 'v': v}

    val = [sets[('FF++ val', c)] for c in ('c23', 'c40')]
    frame_thr = mm.best_threshold(np.concatenate([s['y'] for s in val]), np.concatenate([s['cách 1'] for s in val]))
    print(f'ngưỡng mức khung cách 1 (chọn trên FF++ val): {frame_thr:.3f}')

    rng = np.random.default_rng(SEED)
    rows = []
    for (name, comp), s in sets.items():
        if name == 'FF++ val':
            continue
        for model_name, thrs in (('cách 1', {'khung': frame_thr, 'video': VIDEO_THR}), ('b1_dfd', {'khung': .5, 'video': .5})):
            for level, t in thrs.items():
                res, nv, nf = boot(s[model_name], s['y'], s['v'], t, level, rng)
                rows.append({'mô hình': model_name, 'tập': f'{name} {comp}', 'mức': level, 'ngưỡng': round(t, 3),
                             'số video': nv, 'số khung': nf, **{m: v for m, v in res.items()}})
    p, y, v = load('runs/b1_mix/best.pt', 'dfd', 'c23', False)   # toàn bộ DFD, mô hình chưa thấy DFD
    for level in ('khung', 'video'):
        res, nv, nf = boot(p, y, v, .5, level, rng)
        rows.append({'mô hình': 'b1_mix (chưa train DFD)', 'tập': 'DFD toàn bộ c23', 'mức': level, 'ngưỡng': .5,
                     'số video': nv, 'số khung': nf, **res})

    out = pd.DataFrame(rows)
    metric_cols = ['AUC', 'acc', 'acc cân bằng', 'đúng thật', 'bắt giả']
    flat = out.drop(columns=metric_cols).copy()
    for m in metric_cols:
        flat[m] = out[m].map(lambda r: r[0])
        flat[f'{m} CI thấp'] = out[m].map(lambda r: r[1])
        flat[f'{m} CI cao'] = out[m].map(lambda r: r[2])
    flat.to_csv(f'{MOUTH_RUN}/results_frame_ci.csv', index=False, encoding='utf-8-sig')
    show = out.drop(columns=metric_cols).copy()
    for m in metric_cols:
        show[m] = out[m].map(lambda r: f'{r[0]:.3f} [{r[1]:.3f}–{r[2]:.3f}]' if m == 'AUC'
                             else f'{100 * r[0]:.1f} [{100 * r[1]:.1f}–{100 * r[2]:.1f}]')
    pd.set_option('display.width', 300)
    print(show.to_string(index=False))


if __name__ == '__main__':
    main()
