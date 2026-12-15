"""Grad-CAM của đầu phân loại thật/giả: mô hình nhìn vào vùng nào của mặt khi chấm "giả".

Bản đồ ở tầng 1/32 (7×7): đúng đặc trưng mà đầu nhị phân lấy trung bình (với GAP + 1 lớp tuyến tính,
Grad-CAM trùng CAM). shortcut: 7×7 phóng lên 224 nên mỗi ô ~32 px; muốn chi tiết hơn phải móc
gradient vào trạng thái ẩn trước patch merging (feature_maps 1/16 của HF là bản chuẩn hoá tách khỏi đồ thị).
Đo: phần "khối lượng" bản đồ rơi vào khung miệng / mắt / mũi (MediaPipe,
data/index_clips_ff/landmarks.csv) chia cho diện tích khung đó (> 1 = chú ý hơn mức đều).
Chạy: python src/gradcam.py runs/b1_dfd/best.pt
→ <run>/gradcam/regions.csv, <run>/gradcam/examples_<mức nén>.jpg
"""
import os
import sys

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import METHODS, MEAN, STD
from evaluate import eval_loader, load_checkpoint

STEP = 4   # lấy 1/4 số khung test (8 khung mỗi video) cho phần đo
REGIONS = {'miệng': 'mouth', 'mắt trái': 'leye', 'mắt phải': 'reye', 'mũi': 'nose'}
# ảnh minh hoạ: (kiểu, video); 494_445 và 073_024 là NT mô hình bỏ sót ở cả c23 và c40
EXAMPLES = [('NeuralTextures', '724_725'), ('NeuralTextures', '953_974'),
            ('NeuralTextures', '494_445'), ('NeuralTextures', '073_024'),
            ('Deepfakes', '953_974'), ('original', '953')]


def gradcam(model, x):
    """Xác suất giả và bản đồ (N,224,224) chuẩn hoá về [0,1] mỗi ảnh."""
    f = model.net.backbone.forward_with_filtered_kwargs(x).feature_maps[-1]
    logit = model.bin_head(f.mean((2, 3)))[:, 0]   # như SwinUperNet.forward, cls_pool='gap'
    g, = torch.autograd.grad(logit.sum(), [f])
    c = F.relu((g.mean((2, 3), keepdim=True) * f).sum(1, keepdim=True))
    c = F.interpolate(c, size=x.shape[2:], mode='bilinear', align_corners=False)[:, 0]
    c = c / (c.flatten(1).max(1).values[:, None, None] + 1e-8)
    return torch.sigmoid(logit).detach(), c.detach()


def overlay(img, cam):
    """Phủ bản đồ nhiệt Grad-CAM (0..1) lên ảnh BGR."""
    heat = cv2.applyColorMap((255 * cam).astype(np.uint8), cv2.COLORMAP_JET)
    return cv2.addWeighted(img, 0.5, heat, 0.5, 0)


def to_bgr(x):
    """Tensor ảnh đã chuẩn hoá (CHW) → ảnh BGR uint8 để vẽ bằng OpenCV."""
    img = x.permute(1, 2, 0).cpu().numpy() * STD + MEAN
    return cv2.cvtColor((img.clip(0, 1) * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    """Tính Grad-CAM trên ảnh FF++ test (c23, c40), đo mức chú ý vào miệng/mắt/mũi, lưu bảng và ảnh mẫu."""
    ckpt = sys.argv[1]
    out_dir = os.path.join(os.path.dirname(ckpt), 'gradcam')
    os.makedirs(out_dir, exist_ok=True)
    # MediaPipe không thấy mặt ở vài khung (ô trống): bỏ các khung đó khỏi phần đo
    boxes = pd.read_csv('data/index_clips_ff/landmarks.csv').set_index('frame').dropna()
    have = set(boxes.index)
    rows = []
    for comp in ('c23', 'c40'):
        model, cfg, _, device = load_checkpoint(ckpt, comp)
        model.eval()
        loader = eval_loader(cfg, 'test')
        ds = loader.dataset
        keep = [i for i in range(0, len(ds), STEP) if ds.rows[i][0] in have]
        dl = DataLoader(Subset(ds, keep), batch_size=16, num_workers=cfg['num_workers'])
        k = 0
        for x, _, label, method in tqdm(dl, desc=f'grad-cam {comp}'):
            p, cam = gradcam(model, x.to(device))
            cam = cam.cpu().numpy()
            for j in range(len(x)):
                frame = ds.rows[keep[k]][0]
                k += 1
                b = boxes.loc[frame]
                mass = cam[j] / (cam[j].sum() + 1e-8)
                r = {'nén': comp, 'kiểu': METHODS[int(method[j])], 'p': float(p[j])}
                for name, key in REGIONS.items():
                    x1, y1, x2, y2 = (int(round(float(b[f'{key}_{s}']))) for s in ('x1', 'y1', 'x2', 'y2'))
                    x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, 224), min(y2, 224)
                    area = max(x2 - x1, 0) * max(y2 - y1, 0) / 224 ** 2
                    r[name] = mass[y1:y2, x1:x2].sum() / area if area else np.nan
                rows.append(r)

        # ảnh minh hoạ: khung giữa video, cột = ảnh | Grad-CAM
        tiles = []
        for meth, video in EXAMPLES:
            idx = [i for i, r in enumerate(ds.rows) if r[3] == f'{meth}/{video}']
            x = torch.stack([ds[idx[len(idx) // 2]][0]]).to(device)
            p, cam = gradcam(model, x)
            img = to_bgr(x[0])
            tile = np.hstack([img, overlay(img, cam[0].cpu().numpy())])
            cv2.putText(tile, f'{meth[:14]} {video} p={float(p[0]):.2f}', (4, 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(tile)
        cv2.imwrite(os.path.join(out_dir, f'examples_{comp}.jpg'), np.vstack(tiles))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, 'regions.csv'), index=False)
    df['đúng'] = np.where(df['kiểu'] == 'original', df.p < .5, df.p >= .5)
    pd.set_option('display.width', 200)
    print('Chú ý / diện tích từng vùng (1 = đều như phần còn lại), trung bình theo khung:')
    print(df.groupby(['nén', 'kiểu'])[list(REGIONS)].mean().round(2).to_string())
    print('\nNeuralTextures: khung chấm đúng (giả) và chấm sai (thật):')
    nt = df[df['kiểu'] == 'NeuralTextures']
    print(nt.groupby(['nén', 'đúng'])[list(REGIONS)].mean().round(2).to_string())


if __name__ == '__main__':
    main()
