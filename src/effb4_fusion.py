"""Gộp thêm baseline EfficientNet-B4 (runs/effb4) vào cách 1 của demo, mức video:
  cách 1 (demo)         (mặt + miệng) / 2, mặt = b1_dfd gốc + lật, miệng = mouth_even gốc + lật
  + EffB4 chia đều      (mặt + miệng + EffB4) / 3
  + EffB4 trọng số val  (1 − w)·cách 1 + w·EffB4, w chọn theo AUC video FF++ val (trung bình c23 / c40)
Ngưỡng chọn trên FF++ val c23 + c40 cho từng cách; Celeb-DF chỉ để thử chéo. Khoảng tin cậy bootstrap theo video.
Dùng xác suất từng khung đã lưu (baseline_cnn.py, mouth_fusion.py, tta_median.py), không cần GPU.
Chạy: python src/effb4_fusion.py → runs/effb4/fusion.csv
"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import mouth_model as mm
from frame_ci import SPLIT, boot
from tta_median import load

WEIGHTS = np.round(np.arange(0.1, 0.61, 0.1), 1)


def video(p, s):
    """Gộp xác suất khung thành mức video: trả về (xác suất video, nhãn video)."""
    g = pd.DataFrame({'p': p, 'y': s['y'], 'v': s['v']}).groupby('v')
    return g.p.mean().to_numpy(), g.y.first().to_numpy()


def main():
    """So sánh cách 1 với cách 1 + EffB4 (chia đều, trọng số chọn trên val); ghi runs/effb4/fusion.csv."""
    sets = {}
    for name, comp, _, _, _, sp in mm.EVAL:
        p0, y, v = load(mm.B1, sp, comp, False)
        p1, _, _ = load(mm.B1, sp, comp, True)
        tag = f'{SPLIT[name]}_{comp}'
        m0 = np.load(f'runs/mouth_even/frame_probs_{tag}.npz')['p']
        m1 = np.load(f'runs/mouth_even/frame_probs_flip_{tag}.npz')['p']
        eff = np.load(f'runs/effb4/frame_probs_{tag}.npz')['p']
        assert len(p0) == len(m0) == len(m1) == len(eff), (name, comp)
        sets[(name, comp)] = {'c1': ((p0 + p1) / 2 + (m0 + m1) / 2) / 2, 'eff': eff, 'y': y, 'v': v}
    val = [sets[('FF++ val', c)] for c in ('c23', 'c40')]
    # trung bình khung rồi trung bình video = trung bình video từng mô hình rồi gộp: gộp ở mức khung được
    auc = lambda w: np.mean([roc_auc_score(*video((1 - w) * s['c1'] + w * s['eff'], s)[::-1]) for s in val])
    w = max(WEIGHTS, key=auc)
    print('AUC video val theo trọng số EffB4:', {float(x): round(auc(x), 4) for x in WEIGHTS}, '→ chọn', w)
    variants = {'cách 1 (demo)': 0.0, 'cách 1 + EffB4 chia đều': 1 / 3, f'cách 1 + EffB4 (w = {w})': w}
    rng, rows = np.random.default_rng(0), []
    for vname, wv in variants.items():
        f = lambda s: (1 - wv) * s['c1'] + wv * s['eff']
        pv, yv = zip(*(video(f(s), s) for s in val))
        t = mm.best_threshold(np.concatenate(yv), np.concatenate(pv))
        if wv == 0:
            assert abs(t - 0.657) < 1e-6, t   # khớp ngưỡng của demo (src/demo.py FUSION_THR)
        for (name, comp), s in sets.items():
            if name == 'FF++ val':
                continue
            res, nv, _ = boot(f(s), s['y'], s['v'], t, 'video', rng)
            rows.append({'cách gộp': vname, 'ngưỡng (val)': t, 'tập': f'{name} {comp}', 'số video': nv,
                         **{m: r[0] for m, r in res.items()},
                         **{f'{m} CI': f'{r[1]:.3f}–{r[2]:.3f}' for m, r in res.items()}})
    df = pd.DataFrame(rows)
    df.to_csv('runs/effb4/fusion.csv', index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    for m in ('acc cân bằng', 'AUC'):
        print(f'\n=== {m} (mức video, ngưỡng chọn trên FF++ val)')
        print(df.pivot(index='tập', columns='cách gộp', values=m).round(3).to_string())
    print('\n=== khoảng tin cậy 95 % acc cân bằng')
    print(df.pivot(index='tập', columns='cách gộp', values='acc cân bằng CI').to_string())


if __name__ == '__main__':
    main()
