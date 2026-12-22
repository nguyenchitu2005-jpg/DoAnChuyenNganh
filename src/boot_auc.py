"""Khoảng tin cậy 95% (bootstrap ghép cặp theo video) cho chênh lệch AUC video giữa hai cách chấm.

python src/boot_auc.py runs/altfreeze "b1_mix (trung bình khung)" runs/altfreeze "altfreeze (logit đoạn)"
Đọc runs/<run>/probs_<tập>.csv (src/altfreeze.py), ghép theo video; in AUC hai bên, chênh lệch và CI.
"""
import glob
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def main(run_a, col_a, run_b, col_b, n=2000):
    """In AUC hai cách chấm, chênh lệch và CI 95% bootstrap cho mỗi tập test trong run_a."""
    rng = np.random.default_rng(0)
    for f in sorted(glob.glob(f'{run_a}/probs_*.csv')):
        if '_val_' in f:
            continue
        a = pd.read_csv(f, index_col=0)
        b = pd.read_csv(f'{run_b}/{os.path.basename(f)}', index_col=0)
        assert a.index.equals(b.index), f'{f}: video không khớp'
        y, pa, pb = a.y.to_numpy(), a[col_a].to_numpy(), b[col_b].to_numpy()
        d = []
        for _ in range(n):
            i = rng.integers(0, len(y), len(y))
            if 0 < y[i].sum() < len(i):
                d.append(roc_auc_score(y[i], pb[i]) - roc_auc_score(y[i], pa[i]))
        lo, hi = np.percentile(d, [2.5, 97.5])
        print(f'{os.path.basename(f)[6:-4]:16s} {roc_auc_score(y, pa):.3f} → {roc_auc_score(y, pb):.3f}  '
              f'chênh {roc_auc_score(y, pb) - roc_auc_score(y, pa):+.3f}  CI95 [{lo:+.3f}, {hi:+.3f}]'
              + ('  *' if lo > 0 or hi < 0 else ''))


if __name__ == '__main__':
    main(*sys.argv[1:5])
