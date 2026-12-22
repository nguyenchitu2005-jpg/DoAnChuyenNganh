"""Ablation đầu 5 lớp: b1_mix, b1_mix_nocls (cls_weight 0), b1_mix_seed1 (chỉ đổi seed) trên cùng dữ liệu.

Chạy: python src/ablation_cls.py score     chấm (GPU) → runs/ablation_cls/<run>_<tập>.npz; ghi eval_*.json cho run chưa có
      python src/ablation_cls.py compare   AUC / acc cân bằng mức video, CI bootstrap ghép cặp → compare.csv
Điểm video = trung bình khung của (ảnh gốc + ảnh lật)/2; ngưỡng mỗi mô hình chọn trên val c23 + c40.
"""
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

import evaluate as ev
from mouth_model import best_threshold

RUNS, OUT = ['b1_mix', 'b1_mix_nocls', 'b1_mix_seed1'], 'runs/ablation_cls'
SETS = [('val', 'c23'), ('val', 'c40'), ('test', 'c23'), ('test', 'c40'), ('dfdtest', 'c23'),
        ('dfdtest', 'c40'), ('celebdf', 'c23')]


def tag_of(split, comp):
    """Tên tập trong tên file, vd test_c40."""
    return split if comp == 'c23' else f'{split}_{comp}'


def score():
    """Chấm ba checkpoint trên mọi tập, ảnh gốc (kèm chỉ số tô vùng) và ảnh lật."""
    os.makedirs(OUT, exist_ok=True)
    caught, orig = {}, ev.cls_metrics

    def keep(p, c, y, m, v):
        """Giữ xác suất từng khung mà run_eval vốn bỏ đi."""
        caught.update(p=p, y=y, v=np.array(v))
        return orig(p, c, y, m, v)
    ev.cls_metrics = keep
    for run in RUNS:
        for split, comp in SETS:
            tag = tag_of(split, comp)
            path = f'{OUT}/{run}_{tag}.npz'
            if os.path.isfile(path):
                continue
            model, cfg, ckpt, dev = ev.load_checkpoint(f'runs/{run}/best.pt', comp)
            if split == 'dfdtest':
                cfg = dict(cfg, index_dir='data/index_dfdtest' + ('' if comp == 'c23' else '_c40'))
            elif split == 'celebdf':
                cfg = dict(cfg, data_root='data/clips_celebdf', index_dir='data/index_celebdf')
            loader = ev.eval_loader(cfg, 'dfd' if split == 'dfdtest' else split)
            summary = ev.run_eval(model, loader, dev, cfg['threshold'], desc=f'{run} {tag}')
            js = f'runs/{run}/eval_{tag}.json'
            old = json.load(open(js, encoding='utf-8'))['metrics'] if run == 'b1_mix' and os.path.isfile(js) else None
            if run != 'b1_mix':
                with open(js, 'w', encoding='utf-8') as f:
                    json.dump({'epoch': ckpt['epoch'], 'split': split, 'compression': comp, 'cascade': False,
                               'fraction': 1.0, 'metrics': summary}, f, indent=2)
            flip = []
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                for x, *_ in tqdm(loader, desc=f'{run} {tag} lật', leave=False):
                    out = model(torch.flip(x, dims=[3]).to(dev, non_blocking=True), with_cls=True)
                    flip.append(torch.sigmoid(out[1].float()).cpu().numpy())
            auc = summary['cls']['video']['bin_auc']
            print(run, tag, len(caught['p']), 'khung | AUC video (không lật)', round(auc, 4),
                  '| số cũ', round(old['cls']['video']['bin_auc'], 4) if old else '-', flush=True)
            np.savez(path, flip=np.concatenate(flip), **caught)


def rates(y, p, t):
    """(đúng thật, bắt giả) ở ngưỡng t."""
    return (p[y == 0] < t).mean(), (p[y == 1] >= t).mean()


def compare(n=2000):
    """So nocls và seed1 với b1_mix: chênh lệch kèm CI 95%, ghi compare.csv."""
    tab = {}
    for split, comp in SETS:
        cols = {}
        for run in RUNS:
            d = np.load(f'{OUT}/{run}_{tag_of(split, comp)}.npz')
            g = pd.DataFrame({'p': (d['p'] + d['flip']) / 2, 'y': d['y'], 'v': d['v']}).groupby('v')
            cols[run], y = g.p.mean(), g.y.first()
            assert 'y' not in cols or cols['y'].equals(y)
            cols['y'] = y
        tab[(split, comp)] = pd.DataFrame(cols)
    val = pd.concat([tab[('val', c)] for c in ('c23', 'c40')])
    thr = {r: best_threshold(val.y.to_numpy(), val[r].to_numpy()) for r in RUNS}
    print('ngưỡng', thr)
    rows = []
    for (split, comp), d in tab.items():
        y, method = d.y.to_numpy(), d.index.str.split('/').str[0].to_numpy()
        subsets = {'': np.ones(len(y), bool)}
        if split == 'test':
            subsets[' NT'] = (y == 0) | (method == 'NeuralTextures')
        for name, k in subsets.items():
            yy, P = y[k], {r: d[r].to_numpy()[k] for r in RUNS}
            i0, i1, rng = np.flatnonzero(yy == 0), np.flatnonzero(yy == 1), np.random.default_rng(0)
            idx = [np.r_[rng.choice(i0, len(i0)), rng.choice(i1, len(i1))] for _ in range(n)]
            f = {'AUC': lambda r, i: roc_auc_score(yy[i], P[r][i]),
                 'acc': lambda r, i: np.mean(rates(yy[i], P[r][i], thr[r]))}
            row = {'tập': tag_of(split, comp) + name, 'n': len(yy)}
            for m, g in f.items():
                full = np.arange(len(yy))
                row |= {f'{m} {r}': round(g(r, full), 4) for r in RUNS}
                base = np.array([g('b1_mix', i) for i in idx])
                for r in RUNS[1:]:
                    lo, hi = np.percentile(np.array([g(r, i) for i in idx]) - base, [2.5, 97.5])
                    row[f'd{m} {r}'] = (f"{100 * (g(r, full) - g('b1_mix', full)):+.1f} [{100 * lo:+.1f}; {100 * hi:+.1f}]"
                                        + (' *' if lo > 0 or hi < 0 else ''))
            rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(f'{OUT}/compare.csv', index=False, encoding='utf-8-sig')
    for m in ('AUC', 'acc'):
        print(df[['tập', 'n'] + [c for c in df if c.startswith((m, 'd' + m))]].to_string(index=False))


if __name__ == '__main__':
    {'score': score, 'compare': compare}[sys.argv[1]]()
