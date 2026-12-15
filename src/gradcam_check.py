"""Kiểm chứng Grad-CAM (độ trung thực, phép thử "che vùng"): nếu Grad-CAM đúng là chỗ mô hình dựa
vào để nói "giả" thì che chỗ đó phải làm xác suất giả giảm mạnh hơn che cùng diện tích ở chỗ khác.

Ảnh giả FF++ test (1/4 số khung như src/gradcam.py), mỗi mức che 5 / 10 / 20 % diện tích ảnh:
- top:    che các pixel Grad-CAM cao nhất của chính ảnh đó
- khác:   che theo Grad-CAM của một ảnh khác trong batch (cùng hình dạng vùng, sai chỗ)
- bottom: che các pixel Grad-CAM thấp nhất
Che = gán màu trung bình (0 sau chuẩn hoá), hoặc --blur: thay bằng ảnh làm mờ Gauss (mảng xám tự tạo
dấu vết lạ: che càng nhiều p càng ít giảm). Xác suất từ đầu phân loại, ảnh không lật.
Chạy: python src/gradcam_check.py runs/b1_dfd/best.pt [--blur]
→ <run>/gradcam/faithfulness{,_blur}{,_raw}.csv
"""
import os
import sys

import pandas as pd
import torch
from torchvision.transforms.functional import gaussian_blur
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from dataset import METHODS
from evaluate import eval_loader, load_checkpoint
from gradcam import STEP, gradcam

LEVELS = (0.05, 0.10, 0.20)


def top_mask(cam, frac, largest=True):
    """Mặt nạ (N,H,W) che đúng frac số pixel có Grad-CAM cao nhất (hoặc thấp nhất) mỗi ảnh."""
    flat = cam.flatten(1)
    k = int(frac * flat.shape[1])
    idx = flat.argsort(1, descending=largest)[:, :k]
    return torch.zeros_like(flat, dtype=torch.bool).scatter_(1, idx, True).view_as(cam)


@torch.no_grad()
def fake_prob(model, x):
    """Xác suất giả từ đầu phân loại nhị phân."""
    with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == 'cuda'):
        return torch.sigmoid(model(x, with_cls=True)[1].float())


def occlude(x, m, blurred=None):
    """Che các pixel có m = True: gán 0 (màu trung bình) hoặc thay bằng ảnh mờ `blurred`."""
    if blurred is None:
        return x.masked_fill(m[:, None], 0.0)
    return torch.where(m[:, None], blurred, x)


def main():
    """Đo mức giảm xác suất giả khi che vùng Grad-CAM top / ảnh khác / bottom ở 5–20 % diện tích."""
    ckpt = sys.argv[1]
    blur = '--blur' in sys.argv[2:]
    tag = '_blur' if blur else ''
    out_dir = os.path.join(os.path.dirname(ckpt), 'gradcam')
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    for comp in ('c23', 'c40'):
        model, cfg, _, device = load_checkpoint(ckpt, comp)
        model.eval()
        ds = eval_loader(cfg, 'test').dataset
        keep = list(range(0, len(ds), STEP))
        dl = DataLoader(Subset(ds, keep), batch_size=16, num_workers=cfg['num_workers'], drop_last=True)
        for x, _, label, method in tqdm(dl, desc=f'che vùng {comp}'):
            fake = label.bool()
            if fake.sum() < 2:   # baseline "khác" cần ít nhất 2 ảnh giả trong batch
                continue
            x, method = x[fake].to(device), method[fake]
            p0, cam = gradcam(model, x)
            other = cam.roll(1, dims=0)
            blurred = gaussian_blur(x, 31, 10.0) if blur else None
            r = {'nén': [comp] * len(x), 'kiểu': [METHODS[int(m)] for m in method], 'p': p0.cpu().numpy()}
            for f in LEVELS:
                for name, m in (('top', top_mask(cam, f)), ('khác', top_mask(other, f)),
                                ('bottom', top_mask(cam, f, largest=False))):
                    r[f'{name}_{int(100 * f)}'] = fake_prob(model, occlude(x, m, blurred)).cpu().numpy()
            rows.append(pd.DataFrame(r))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(os.path.join(out_dir, f'faithfulness{tag}_raw.csv'), index=False)

    out = []
    for (comp, meth), g in list(df.groupby(['nén', 'kiểu'])) + [((c, 'Tất cả'), g) for c, g in df.groupby('nén')]:
        hit = g.p >= 0.5   # chỉ khung mô hình đang bắt được: che có làm "lật" thành thật không
        for f in LEVELS:
            row = {'nén': comp, 'kiểu': meth, 'che (%)': int(100 * f), 'số ảnh': len(g), 'p gốc': g.p.mean()}
            for name in ('top', 'khác', 'bottom'):
                q = g[f'{name}_{int(100 * f)}']
                row[f'giảm p ({name})'] = (g.p - q).mean()
                row[f'lật thành thật ({name})'] = (q[hit] < 0.5).mean()
            out.append(row)
    res = pd.DataFrame(out)
    res.to_csv(os.path.join(out_dir, f'faithfulness{tag}.csv'), index=False)
    pd.set_option('display.width', 250)
    print(res.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
