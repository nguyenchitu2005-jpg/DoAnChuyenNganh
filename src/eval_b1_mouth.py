"""Chấm b1_mouth (B1 + nhánh miệng) so với b1_dfd: acc cân bằng ngưỡng 0,5 và ngưỡng chọn trên FF++ val
(c23 + c40), AUC, AUC NeuralTextures. python src/eval_b1_mouth.py runs/b1_mouth/best.pt"""
import os
import sys

import pandas as pd

from mouth_model import best_threshold, scores
from tta_median import load

SETS = [('FF++ test', 'test', 'c23'), ('FF++ test', 'test', 'c40'), ('DFD test', 'dfd', 'c23'),
        ('DFD test', 'dfd', 'c40'), ('Celeb-DF', 'celebdf', 'c23')]


def videos(ckpt, split, comp):
    """Bảng mức video (xác suất trung bình, nhãn) của một checkpoint trên split và mức nén."""
    p, y, v = load(ckpt, split, comp, False)
    return pd.DataFrame({'p': p, 'y': y, 'v': v}).groupby('v').agg(p=('p', 'mean'), y=('y', 'first'))


def main():
    """Chấm b1_dfd và các checkpoint truyền vào ở ngưỡng 0,5 và ngưỡng chọn trên FF++ val."""
    rows = []
    for ckpt in ['runs/b1_dfd/best.pt'] + sys.argv[1:]:
        val = pd.concat([videos(ckpt, 'val', c) for c in ('c23', 'c40')])
        t = best_threshold(val.y.to_numpy(), val.p.to_numpy())
        for name, split, comp in SETS:
            d = videos(ckpt, split, comp)
            y, p, method = d.y.to_numpy(), d.p.to_numpy(), d.index.str.split('/').str[0].to_numpy()
            r = scores(y, p, method)
            r['acc cb (ngưỡng val)'] = scores(y, p, method, t)['acc cân bằng']
            rows.append({'mô hình': ckpt, 'tập': f'{name} {comp}', 'ngưỡng val': t,
                         **{k: round(100 * v if k not in ('AUC', 'AUC NT') else v, 3) for k, v in r.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(sys.argv[-1]), 'compare.csv'), index=False)
    print(df.to_string())


if __name__ == '__main__':
    main()
