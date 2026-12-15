"""Chấm tô vùng của nhiều checkpoint trên CÙNG ảnh test, so với cả mask chênh lệch v1 (index_bd)
lẫn v2 (index_bd2): một lượt chạy mô hình, đo hai bộ mask (ảnh như nhau, chỉ cột mask khác).
Chạy: python src/eval_seg_masks.py runs/b1_diff/best.pt runs/b1_diff2/best.pt → runs/seg_masks_compare.csv
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import MASK_THRESHOLD, FaceSegDataset, eval_transform
from evaluate import load_checkpoint
from metrics import SegMetrics

OUT = 'runs/seg_masks_compare.csv'
MASKS = {'v1': 'data/index_bd', 'v2': 'data/index_bd2'}
SETS = [('test', 'c23'), ('test', 'c40'), ('dfd', 'c23'), ('dfd', 'c40')]


class TwoMasks(FaceSegDataset):
    """Mẫu của bộ v2, thêm mask v1 của cùng ảnh."""
    def __init__(self, split, comp, size):
        """Đọc index mask v2 làm dữ liệu chính và giữ thêm đường dẫn mask v1 cùng thứ tự khung."""
        sfx = '' if comp == 'c23' else '_' + comp
        root = 'data/clips_dfd' + sfx
        super().__init__(f"{MASKS['v2']}{sfx}/{split}.csv", root, eval_transform(size))
        v1 = pd.read_csv(f"{MASKS['v1']}{sfx}/{split}.csv", dtype=str, keep_default_na=False)
        assert list(v1.frame) == [r[0] for r in self.rows], (split, comp)
        self.v1 = list(v1['mask'])

    def __getitem__(self, i):
        x, y2, label, method = super().__getitem__(i)
        if self.v1[i]:
            m = cv2.imread(os.path.join(self.root, self.v1[i]), cv2.IMREAD_GRAYSCALE)
            y1 = torch.from_numpy((m > MASK_THRESHOLD).astype(np.float32))[None]
        else:
            y1 = torch.zeros_like(y2)
        return x, y1, y2, label, method


@torch.no_grad()
def main():
    """Chấm tô vùng của từng checkpoint so với cả hai loại mask; ghi bảng vào OUT."""
    names = [os.path.basename(os.path.dirname(ck)) for ck in sys.argv[1:]]
    # giữ số của các mô hình đã chấm trước, chỉ thay mô hình chấm lại lần này
    old = pd.read_csv(OUT) if os.path.isfile(OUT) else pd.DataFrame(columns=['mô hình'])
    rows = old[~old['mô hình'].isin(names)].to_dict('records')
    for ck, name in zip(sys.argv[1:], names):
        model, cfg, ckpt, device = load_checkpoint(ck)
        for split, comp in SETS:
            ds = TwoMasks(split, comp, cfg['image_size'])
            met = {k: SegMetrics(threshold=cfg['threshold']) for k in MASKS}
            for x, y1, y2, label, method in tqdm(DataLoader(ds, 32, num_workers=6), desc=f'{name} {split} {comp}'):
                with torch.autocast('cuda', dtype=torch.float16):
                    out = model(x.to(device, non_blocking=True), with_cls=model.multitask)
                p = torch.sigmoid((out[0] if model.multitask else out).float())
                met['v1'].update(p, y1, label, method)
                met['v2'].update(p, y2, label, method)
            for k, m in met.items():
                s = m.summary()
                nt = s.get('NeuralTextures', {})
                rows.append({'mô hình': name, 'tập': f'{split} {comp}', 'mask': k,
                             'báo nhầm thật': s['real_all']['false_alarm'],
                             **{f'IoU {meth}': s.get(meth, {}).get('iou') for meth in
                                ('Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures', 'DFD', 'fake_all')},
                             'precision NT': nt.get('precision'), 'recall NT': nt.get('recall')})
            pd.DataFrame(rows).to_csv(OUT, index=False, encoding='utf-8-sig')
            print(pd.DataFrame(rows[-2:]).round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
