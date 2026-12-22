"""Thử AltFreezing (Wang và cộng sự, CVPR 2023) trên Swin-T + UperNet: thêm phần thời gian rồi đóng băng
xen kẽ phần không gian / phần thời gian khi train. Chỉ train trên FF++ (c23 + c40), không dùng DFD.
Kết quả (10–12/12/2026): không bản nào học được thông tin thời gian, không hơn b1_mix; hướng này đã dừng.

Hai cách gắn phần thời gian:
- Mặc định: Transformer thời gian (TT) 2 lớp gắn lên b1_mix đã train. Mỗi khung → véc-tơ GAP 1/32 (768)
  → chiếu 256 + vị trí → TT → trung bình → logit thời gian. Logit đoạn = trung bình logit nhị phân từng
  khung + logit thời gian. Lớp cuối TT khởi tạo 0 nên lúc đầu mô hình đúng bằng b1_mix.
  --tt-grid: TT chạy theo thời gian tại từng ô 14×14 của đặc trưng 1/16 thay vì trên véc-tơ GAP.
- --in-swin (giống AltFreezing gốc): TemporalConv (tích chập k=3 theo thời gian) sau mỗi khối trong 12 khối
  Swin, Swin + UperNet khởi tạo ADE20K (train gần như từ đầu), không có TT ở trên.

Đóng băng xen kẽ: mỗi chu kỳ --is bước chỉ train phần thời gian, rồi --it bước chỉ train Swin + UperNet
(bài báo dùng 20:1). Loss = BCE đoạn + L_seg từng khung + 0,5·CE 5 lớp (bản TT: bước train TT chỉ BCE đoạn).
--tdrop: biến đoạn thật thành giả bằng temporal dropout/repeat như bài báo.
Đoạn: 8 khung liên tiếp (data/clips_dfd), hoặc 16 khung với --clip16 (data/clips16c, run_clips16c*.sh).

Chấm: trung bình xác suất các đoạn mỗi video; so b1_mix (trung bình khung, trên cùng các đoạn) với mô hình
mới (trung bình khung và logit đoạn); --shuffle-eval chấm thêm khi xáo thứ tự khung. Ngưỡng chọn trên FF++ val
c23 + c40; chọn epoch theo AUC video val của logit đoạn. So hai cột bằng src/boot_auc.py.

python src/altfreeze.py --samples 512 --epochs 1 --name altfreeze_smoke   # chạy thử
python src/altfreeze.py                → runs/altfreeze/{best.pt,history.jsonl,probs_*.csv,result.csv}
python src/altfreeze.py --in-swin --epochs 1 --lr 1e-4 --is 1 --tdrop 0.5 --tlr 10 --shuffle-eval --name sw_td10
"""
import argparse
import csv
import json
import os
import random
import time

import cv2
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

import mouth_model as mm
from dataset import MASK_THRESHOLD, METHODS, eval_transform, train_transform
from evaluate import load_checkpoint
from models import build_model

# ---------------------------------------------------------------- cấu hình (--clip16 đổi T, batch, dữ liệu)
T, CLIP_BS, SIZE = 8, 2, 224   # 2 đoạn × 8 khung = 16 ảnh mỗi batch, như batch của B1
MICRO = CLIP_BS   # số đoạn mỗi lượt qua GPU (< CLIP_BS: cộng dồn gradient)
INIT = 'runs/b1_mix/best.pt'   # mô hình gốc cho bản TT, và mốc so sánh
TRAIN = [('data/index_b/train.csv', 'data/clips_dfd'), ('data/index_b_c40/train.csv', 'data/clips_dfd_c40')]
EVAL = [(n, c, p, r) for n, c, p, r, _, _ in mm.EVAL]   # (tên tập, nén, index, thư mục ảnh)
CACHE = 'runs/altfreeze'   # điểm b1_mix đã chấm trên các đoạn của EVAL, dùng lại giữa các lần chạy


# ---------------------------------------------------------------- dữ liệu: đoạn khung liên tiếp
def load_clips(csv_path, root):
    """Cắt mỗi video thành các đoạn ≤ T khung liên tiếp. Mỗi khung là (ảnh, mask, nhãn, chỉ số phương pháp,
    'phương pháp/video'). Ở train bỏ DFD và actors (chỉ học FF++)."""
    by_vid = {}
    with open(csv_path, newline='', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            if r['method'] in ('DFD', 'actors') and 'train' in csv_path:
                continue
            v = r['method'] + '/' + r['video']
            by_vid.setdefault(v, []).append((int(os.path.basename(r['frame'])[:-4]), (
                f"{root}/{r['frame']}", f"{root}/{r['mask']}" if r['mask'] else '', int(r['label']),
                METHODS.index(r['method']), v)))
    clips = []
    for items in by_vid.values():
        items.sort(key=lambda t: t[0])
        cur, prev = [], None
        for i, r in items:   # đoạn mới khi đủ T khung hoặc khi số khung nhảy xa hơn T
            if cur and (i - prev > T or len(cur) == T):
                clips.append(cur)
                cur = []
            cur.append(r)
            prev = i
        clips.append(cur)
    return clips


class Clips(Dataset):
    """Một phần tử = một đoạn: ảnh (T, 3, H, W), mask (T, 1, H, W), nhãn đoạn, chỉ số phương pháp."""

    def __init__(self, clips, train, tdrop=0.0):
        """clips: danh sách đoạn T khung; train: tăng cường như B1; tdrop: xác suất phá thứ tự thời gian."""
        # T lưu trong đối tượng: worker DataLoader trên Windows nạp lại module nên chỉ thấy T mặc định
        self.clips, self.train, self.tdrop, self.T = clips, train, tdrop, T
        self.tf = train_transform(SIZE) if train else eval_transform(SIZE)
        # cùng một phép biến đổi cho cả T khung, để không tạo nhấp nháy giả giữa các khung
        self.tf.add_targets({**{f'image{k}': 'image' for k in range(1, self.T)},
                             **{f'mask{k}': 'mask' for k in range(1, self.T)}})

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, i):
        clip = self.clips[i]
        clip = clip + [clip[-1]] * (self.T - len(clip))   # đoạn thiếu khung: lặp khung cuối
        y = float(clip[0][2])
        if self.train and not y and random.random() < self.tdrop:
            clip, y = temporal_corrupt(clip, self.T), 1.0
        data = {}
        for k, (img, mask, label, _, _) in enumerate(clip):
            s = str(k) if k else ''
            data['image' + s] = cv2.cvtColor(cv2.imread(img), cv2.COLOR_BGR2RGB)
            data['mask' + s] = ((cv2.imread(mask, cv2.IMREAD_GRAYSCALE) > MASK_THRESHOLD).astype(np.uint8)
                                if label and mask and self.train   # lúc chấm chỉ cần nhãn
                                else np.zeros(data['image' + s].shape[:2], np.uint8))
        out = self.tf(**data)
        keys = [str(k) if k else '' for k in range(self.T)]
        x = torch.stack([out['image' + s] for s in keys])
        if self.train and self.tdrop:   # khung lặp của tdrop trùng tuyệt đối (video thật không có cặp nào):
            x = x + torch.randn_like(x) * (1.5 / 255 / 0.226)   # nhiễu riêng từng khung ~1,5 mức xám để không học lối tắt đó
        return (x,
                torch.stack([out['mask' + s] for s in keys])[:, None].float(),
                y, clip[0][3])


def temporal_corrupt(clip, T=T):
    """Temporal dropout/repeat của AltFreezing trên đoạn thật (gán nhãn giả, không gian vẫn thật, mask 0):
    repeat = đứng hình 1–3 khung; dropout = nhảy cóc 1–3 khung (bù cho đủ T bằng lặp ở chỗ ngẫu nhiên)."""
    j, k = random.randrange(1, T - 1), random.randint(1, 3)
    if random.random() < 0.5:   # repeat: 0..j, j×k, j+1.. (cắt còn T)
        idx = list(range(j + 1)) + [j] * k + list(range(j + 1, T))
    else:   # dropout: 0..j, j+1+k..T-1; chỉ có T khung nên bù k khung bằng lặp tại một chỗ ngẫu nhiên
        idx = list(range(j + 1)) + list(range(j + 1 + k, T))
        p = random.randrange(len(idx))
        idx = idx[:p + 1] + [idx[p]] * (T - len(idx)) + idx[p + 1:]
    return [clip[i] for i in idx[:T]]


# ---------------------------------------------------------------- mô hình
class TemporalConv(nn.Module):
    """Phần thời gian gắn sau một khối Swin (như lớp 3×1×1 của AltFreezing): (B·T, L, C) → cộng thêm tích
    chập theo T (từng kênh, tại từng vị trí) rồi Linear; Linear khởi tạo 0 nên lúc đầu không đổi gì."""

    def __init__(self, dim):
        """Lớp cuối khởi tạo 0: lúc đầu lớp này là phép đồng nhất, B1 chạy y như cũ."""
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, dim, 3, padding=1, groups=dim)
        self.fc = nn.Linear(dim, dim)
        nn.init.zeros_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)
        self.T = T

    def forward(self, x):
        """Phần dư: tích chập depthwise 3 khung dọc trục thời gian trên token của khối Swin."""
        n, length, c = x.shape   # (B·T, L, C) → (B·L, C, T): tích chập chạy dọc trục thời gian
        h = self.norm(x).view(n // self.T, self.T, length, c).permute(0, 2, 3, 1).reshape(-1, c, self.T)
        h = self.conv(h).view(n // self.T, length, c, self.T).permute(0, 3, 1, 2).reshape(n, length, c)
        return x + self.fc(h)


class AltFreeze(nn.Module):
    """B1 (Swin-T + UperNet + đầu nhị phân / 5 lớp) chạy từng khung, cộng phần thời gian.
    tt: dùng TT ở trên (False: logit đoạn = trung bình khung); grid: TT theo từng ô đặc trưng 1/16;
    in_swin: gắn TemporalConv vào trong Swin bằng forward hook (khối Swin trả về (đầu ra, attn))."""

    def __init__(self, b1, tt=True, grid=False, in_swin=False):
        """b1: mô hình B1; tt: Transformer thời gian trên GAP (hoặc lưới token nếu grid);
        in_swin: chèn TemporalConv sau mỗi khối Swin bằng forward hook."""
        super().__init__()
        self.b1, self.use_tt, self.grid = b1, tt, grid
        self.proj = nn.Linear(b1.net.backbone.channels[2] if grid else b1.bin_head.in_features, 256)
        self.pos = nn.Parameter(torch.zeros(1, T, 256))
        self.tt = nn.TransformerEncoder(nn.TransformerEncoderLayer(256, 4, 512, dropout=0.1, batch_first=True), 2)
        self.out = nn.Linear(256, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.blocks = None
        if in_swin:
            self.blocks = [blk for st in b1.net.backbone.swin.encoder.layers for blk in st.blocks]
            self.temporal = nn.ModuleList(TemporalConv(blk.layernorm_before.normalized_shape[0])
                                          for blk in self.blocks)
            for blk, tc in zip(self.blocks, self.temporal):
                blk.register_forward_hook(lambda m, i, o, tc=tc: (tc(o[0]),) + tuple(o[1:]))
        if grid:   # pos khởi tạo 0 ở bản GAP gần như không học: TT không phân biệt được thứ tự khung
            nn.init.trunc_normal_(self.pos, std=0.02)

    def temporal_params(self):
        """Tham số phần thời gian (mọi thứ ngoài B1): nhóm được train ở các bước khoá không gian."""
        return [p for n, p in self.named_parameters() if not n.startswith('b1.')]

    def forward(self, x, spatial=True):
        """x (B, T, 3, H, W) → logit đoạn (B,), logit nhị phân từng khung (B, T), và nếu `spatial`
        thì thêm logits mask (B·T, 1, H, W) và logits 5 lớp (B·T, 5)."""
        b, x = x.shape[0], x.flatten(0, 1)
        # bản TT ở bước chỉ train TT: Swin không cần gradient (rẻ hơn); bản in-swin luôn cần vì lớp thời gian ở trong
        with torch.set_grad_enabled((spatial or self.blocks is not None) and torch.is_grad_enabled()):
            feats = self.b1.net.backbone.forward_with_filtered_kwargs(x).feature_maps
            pooled = feats[-1].mean((2, 3))
            frame = self.b1.bin_head(pooled)[:, 0].view(b, T)
        if self.grid:   # (B·T, C, h, w) → (B·h·w, T, C): mỗi ô là một chuỗi T token
            f = feats[2]
            tok = f.view(b, T, f.shape[1], -1).permute(0, 3, 1, 2).flatten(0, 1)
            h = self.tt(self.proj(tok) + self.pos).mean(1).view(b, -1, 256)   # trung bình T, rồi các ô
        else:
            h = self.tt(self.proj(pooled.view(b, T, -1)) + self.pos)
        clip = frame.mean(1) + (self.out(h.mean(1))[:, 0] if self.use_tt else 0)
        if not spatial:
            return clip, frame
        seg = F.interpolate(self.b1.net.decode_head(feats), size=x.shape[2:], mode='bilinear', align_corners=False)
        return clip, frame, seg, self.b1.cls_head(pooled)


def build(tt=True, grid=False, in_swin=False):
    """Bản TT: nạp b1_mix rồi gắn TT. Bản --in-swin: Swin + UperNet mới từ ADE20K, gắn TemporalConv
    (tt=False, tức --no-tt, thì không gắn: đối chứng Swin 2D)."""
    if in_swin:
        b1 = build_model('swin_upernet', 'openmmlab/upernet-swin-tiny', multitask=True)
        return AltFreeze(b1, False, in_swin=tt).cuda()
    b1, _, _, _ = load_checkpoint(INIT)
    return AltFreeze(b1, tt, grid).cuda()


# ---------------------------------------------------------------- chấm mức video
@torch.no_grad()
def predict(model, clips, shuffle=False):
    """Mỗi video: xác suất giả trung bình khung, xác suất đoạn (trung bình các đoạn) và nhãn.
    shuffle: xáo thứ tự khung trong đoạn; logit đoạn không đổi nghĩa là phần thời gian không dùng thứ tự."""
    model.eval()
    # đoạn thiếu khung được bù bằng lặp khung = giống temporal repeat (--tdrop): bỏ nếu video còn đoạn đủ T
    full = {c[0][4] for c in clips if len(c) == T}
    clips = [c for c in clips if len(c) == T or c[0][4] not in full]
    pf, pc = [], []
    for x, _, _, _ in tqdm(DataLoader(Clips(clips, False), 32 // T, num_workers=4), leave=False):
        with torch.autocast('cuda', dtype=torch.float16):
            if shuffle:
                x = x[:, torch.randperm(T, generator=torch.Generator().manual_seed(len(pf)))]
            clip, frame = model(x.cuda(), spatial=False)
        pf.append(torch.sigmoid(frame.float()).mean(1).cpu().numpy())
        pc.append(torch.sigmoid(clip.float()).cpu().numpy())
    df = pd.DataFrame({'khung': np.concatenate(pf), 'đoạn': np.concatenate(pc),
                       'y': [c[0][2] for c in clips], 'v': [c[0][4] for c in clips]})
    return df.groupby('v').agg(khung=('khung', 'mean'), đoạn=('đoạn', 'mean'), y=('y', 'first'))


# ---------------------------------------------------------------- train với đóng băng xen kẽ
def train(args):
    """Train rồi lưu best.pt (epoch có AUC video val của logit đoạn cao nhất) và history.jsonl."""
    clips = sum((load_clips(p, r) for p, r in TRAIN), [])
    val = [load_clips(p, r) for n, c, p, r in EVAL if n == 'FF++ val']
    # lấy mẫu cân bằng đoạn thật / giả; args.samples tính theo khung như b1_mix
    labels = np.array([c[0][2] for c in clips])
    w = np.where(labels == 1, 0.5 / labels.sum(), 0.5 / (labels == 0).sum())
    sampler = WeightedRandomSampler(w, args.samples // T, generator=torch.Generator().manual_seed(args.seed))
    print(len(clips), 'đoạn train (FF++ c23 + c40)', flush=True)
    model = build(tt=not args.no_tt, grid=args.tt_grid, in_swin=args.in_swin)
    if not args.in_swin:   # GPU 4 GB: 16 ảnh qua Swin + UperNet; --in-swin vừa 4 GB (3,2 GB), không cần, nhanh hơn ~25%
        model.b1.net.backbone.gradient_checkpointing_enable()
    dl = DataLoader(Clips(clips, True, args.tdrop), CLIP_BS, sampler=sampler, num_workers=4, drop_last=True,
                    persistent_workers=True)
    # hai nhóm tham số, lr riêng: B1 (không gian) và phần thời gian
    tparams = model.temporal_params()
    tlr = args.lr * (args.tlr or (1 if args.in_swin else 10))
    opt = torch.optim.AdamW([{'params': model.b1.parameters(), 'lr': args.lr},
                             {'params': tparams, 'lr': tlr}], weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [args.lr, tlr],
                                                total_steps=args.epochs * len(dl), pct_start=0.05)
    bce, dice = nn.BCEWithLogitsLoss(), smp.losses.DiceLoss('binary', from_logits=True)
    scaler, step = torch.amp.GradScaler(), 0
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, run = time.time(), {}
        for x, m, y, meth in tqdm(dl, desc=f'epoch {epoch}', leave=False):
            spatial = step % (args.Is + args.It) >= args.Is   # Is bước train phần thời gian, rồi It bước train B1
            x, y = x.cuda(non_blocking=True), y.float().cuda()
            if args.in_swin and args.Is:   # nhóm đang khoá không tính gradient trọng số: bước chỉ train
                for p in model.b1.parameters():   # lớp thời gian nhanh hơn ~25% (0,41 so với 0,55 s)
                    p.requires_grad_(spatial)
                for p in tparams:
                    p.requires_grad_(not spatial)
            opt.zero_grad(set_to_none=True)
            loss = 0.0   # cộng dồn gradient: mỗi lượt MICRO đoạn qua GPU, một lần cập nhật cho cả batch
            for xs, ms, ys, mt in zip(*(t.split(MICRO) for t in (x, m, y, meth))):
                with torch.autocast('cuda', dtype=torch.float16):
                    out = model(xs, spatial or args.in_swin)
                part = bce(out[0].float(), ys)
                if spatial or args.in_swin:   # loss đầy đủ: BCE đoạn + L_seg từng khung + 0,5·CE 5 lớp
                    seg, ms = out[2].float(), ms.flatten(0, 1).cuda()
                    part = (part + bce(seg, ms) + dice(seg, ms)
                            + 0.5 * F.cross_entropy(out[3].float(), mt.repeat_interleave(T).cuda()))
                part = part * len(xs) / len(x)
                scaler.scale(part).backward()
                loss = loss + part.detach()
            # đóng băng = bỏ gradient của nhóm đang khoá, để AdamW không cập nhật nó (kể cả weight decay)
            if spatial and args.Is:
                for p in tparams:
                    p.grad = None
            if not spatial and args.in_swin:
                for p in model.b1.parameters():
                    p.grad = None
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            k = 'B1' if spatial else 'TT'   # loss trung bình trượt riêng cho từng loại bước
            run[k] = 0.98 * run.get(k, loss.item()) + 0.02 * loss.item()
        # cuối epoch: AUC video trên FF++ val (trung bình c23 / c40), giữ epoch tốt nhất theo logit đoạn
        res = [predict(model, v) for v in val]
        auc = {s: float(np.mean([roc_auc_score(r.y, r[s]) for r in res])) for s in ('khung', 'đoạn')}
        rec = {'epoch': epoch, 'phút': round((time.time() - t0) / 60, 1), 'loss': run, 'AUC video val': auc}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        with open(f'{args.out}/history.jsonl', 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        if auc['đoạn'] > best:
            best = auc['đoạn']
            torch.save({'model': model.state_dict(), 'epoch': epoch, 'args': vars(args)}, f'{args.out}/best.pt')


# ---------------------------------------------------------------- chạy: train (nếu chưa có best.pt) rồi chấm
def main():
    """Đọc tham số, train (nếu chưa có checkpoint) rồi chấm mọi tập, ghi probs_<tập>.csv."""
    global T, CLIP_BS, MICRO, TRAIN, EVAL, CACHE
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--name', default='altfreeze')
    ap.add_argument('--epochs', type=int, default=3)
    ap.add_argument('--lr', type=float, default=2e-5, help='lr của B1 (Swin + UperNet + các đầu)')
    ap.add_argument('--samples', type=int, default=115123, help='số khung mỗi epoch (như b1_mix)')
    ap.add_argument('--is', dest='Is', type=int, default=20, help='số bước khoá không gian (train phần thời gian)')
    ap.add_argument('--it', dest='It', type=int, default=1, help='số bước khoá thời gian (train B1)')
    ap.add_argument('--tlr', type=float, default=0,
                    help='hệ số lr phần thời gian so với --lr (mặc định: 1 nếu --in-swin, 10 nếu không)')
    ap.add_argument('--no-tt', action='store_true', help='đối chứng: không có phần thời gian (dùng --is 0)')
    ap.add_argument('--in-swin', action='store_true', help='lớp thời gian trong mọi khối Swin, khởi tạo ADE20K')
    ap.add_argument('--tt-grid', action='store_true', help='TT theo thời gian tại từng ô đặc trưng 1/16 thay vì GAP')
    ap.add_argument('--tdrop', type=float, default=0.0,
                    help='xác suất biến đoạn thật thành giả bằng temporal dropout/repeat (AltFreezing)')
    ap.add_argument('--clip16', action='store_true',
                    help='đoạn 16 khung liên tiếp (run_clips16c.sh, run_clips16c_dfd.sh), 2 video mỗi bước cập nhật')
    ap.add_argument('--shuffle-eval', action='store_true', help='chấm thêm logit đoạn khi xáo thứ tự khung')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    if args.clip16:   # 2 đoạn mỗi bước nhưng 1 đoạn mỗi lượt qua GPU (cộng dồn gradient) cho vừa 4 GB
        T, CLIP_BS, MICRO, CACHE = 16, 2, 1, 'runs/altfreeze16'
        TRAIN = [(f'data/index_clips16c{s}/train.csv', f'data/clips16c{s}') for s in ('', '_c40')]
        EVAL = [(n, c, f'data/index_clips16c{s}/{sp}.csv', f'data/clips16c{s}')
                for n, sp in (('FF++ val', 'val'), ('FF++ test', 'test'), ('DFD test', 'dfd'))
                for c, s in (('c23', ''), ('c40', '_c40'))]
        EVAL.append(('Celeb-DF', 'c23', 'data/index_clips16c_celebdf/celebdf.csv', 'data/clips16c_celebdf'))
    args.out = f'runs/{args.name}'
    os.makedirs(args.out, exist_ok=True)
    assert not (args.no_tt and args.Is), '--no-tt cần --is 0 (không có phần thời gian để train)'
    torch.manual_seed(args.seed)
    if not os.path.isfile(f'{args.out}/best.pt'):
        train(args)

    # chấm mô hình tốt nhất và b1_mix trên cùng các đoạn của mọi tập trong EVAL
    ck = torch.load(f'{args.out}/best.pt', weights_only=False)
    print('epoch tốt nhất:', ck['epoch'], flush=True)
    model = build(tt=not args.no_tt, grid=args.tt_grid, in_swin=args.in_swin)
    model.load_state_dict(ck['model'])
    base, sets = None, []
    for name, comp, path, root in EVAL:
        clips = load_clips(path, root)
        tag = f"{name.replace(' ', '_').replace('+', 'p')}_{comp}"
        b = predict(model, clips)
        cached = f'{CACHE}/probs_{tag}.csv'   # điểm b1_mix trên đúng các đoạn này: đỡ ~10 phút mỗi lần chạy
        if os.path.isfile(cached):
            a = pd.read_csv(cached, index_col=0).rename(columns={'b1_mix (trung bình khung)': 'khung'}).reindex(b.index)
        else:
            if base is None:   # chỉ dựng b1_mix khi có tập chưa được cache
                base = build()
            a = predict(base, clips)
        m = pd.DataFrame({'b1_mix (trung bình khung)': a.khung, 'altfreeze (trung bình khung)': b.khung,
                          'altfreeze (logit đoạn)': b.đoạn, 'y': a.y})
        if args.shuffle_eval:
            m['altfreeze (đoạn, xáo khung)'] = predict(model, clips, True).đoạn
        sets.append((name, comp, m))
        if not os.path.isfile(cached):
            os.makedirs(CACHE, exist_ok=True)
            m.to_csv(cached)
        m.to_csv(f'{args.out}/probs_{tag}.csv')
        print('xong', name, comp, flush=True)

    # bảng kết quả: ngưỡng mỗi cách chấm chọn trên FF++ val c23 + c40, đo trên các tập còn lại
    cols = [c for c in sets[0][2].columns if c != 'y']
    val = pd.concat([m for n, _, m in sets if n == 'FF++ val'])
    rows = []
    for c in cols:
        t = mm.best_threshold(val.y.to_numpy(), val[c].to_numpy())
        for name, comp, m in sets:
            if name != 'FF++ val':
                meth = m.index.str.split('/').str[0].to_numpy()
                r = mm.scores(m.y.to_numpy(), m[c].to_numpy(), meth, t)
                rows.append({'tập': f'{name} {comp}', 'cách': c, 'ngưỡng val': t,
                             **{k: round(float(v), 3) for k, v in r.items()}})
    df = pd.DataFrame(rows)
    df.to_csv(f'{args.out}/result.csv', index=False)
    pd.set_option('display.width', 250)
    print(df.to_string(index=False))


if __name__ == '__main__':
    main()
