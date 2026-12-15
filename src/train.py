"""Train một mô hình segmentation vùng giả mạo (kiến trúc trong models.py).

Chạy:  python src/train.py --config configs/<tên>.yaml
Thử nhanh: python src/train.py --config configs/<tên>.yaml --fraction 0.05 --epochs 1
Mỗi epoch: đánh giá trên val, lưu last.pt, và best.pt khi điểm
(IoU ảnh giả + tỉ lệ ảnh thật không bị báo nhầm) / 2 tốt hơn.
Dừng giữa chừng (Ctrl+C, tắt máy) rồi train tiếp từ epoch cuối đã xong:
    python src/train.py --config configs/<tên>.yaml --resume
Giới hạn thời gian mỗi phiên (Kaggle): thêm --max-hours 11.
Fine-tune từ mô hình khác: khoá `init: <best.pt>` trong config (chỉ nạp trọng số).
B1 đa nhiệm: `multitask: true`, L = L_seg + bin_weight·L_bin + cls_weight·L_cls.
C1 ưu tiên phân loại: `cls_pool: mask` (gom đặc trưng nhiều tầng theo mask dự đoán), `select_by: cls`.
B2 nhánh CNN: thêm `cnn_branch: efficientnet_b4`.
B3 nhánh biên: `edge_weight: 1.0` (λ3), `edge_kernel: 5`. B4 nhánh tần số: `freq_branch: srm`.
Train trộn c23 + c40: `mix_c40: true` (đọc thêm <data_root>_c40, <index_dir>_c40; val cũng trộn).
Log TensorBoard: tensorboard --logdir runs
"""
import argparse
import json
import os
import random
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import (METHODS, FaceSegDataset, balanced_sampler, mouth_boxes, split_sources,
                     train_transform)
from evaluate import eval_loader, run_eval
from metrics import format_cls, format_table
from models import build_model

ACTORS = METHODS.index('actors')


def load_config(args):
    """Đọc file YAML cấu hình, ghi đè bằng tham số dòng lệnh, giữ thư mục dữ liệu ở máy nhà."""
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    # thư mục ở máy nhà, để evaluate.py tìm lại dữ liệu khi checkpoint train ở Kaggle (/tmp/faces)
    cfg.setdefault('home_data_root', cfg['data_root'])
    cfg.setdefault('home_index_dir', cfg['index_dir'])
    if cfg.get('mouth_boxes'):
        cfg.setdefault('home_mouth_boxes', cfg['mouth_boxes'])
    for key in ('epochs', 'batch_size', 'lr', 'name', 'data_root', 'index_dir',
                'num_workers', 'init', 'mouth_boxes'):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    cfg['fraction'] = args.fraction
    if args.fraction < 1 and args.name is None:
        cfg['name'] += '_frac{:g}'.format(args.fraction)
    return cfg


def seed_everything(seed):
    """Cố định seed của random, numpy và torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main():
    """Train mô hình theo cấu hình (có thể tiếp tục từ checkpoint), lưu best.pt / last.pt và lịch sử."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--config', required=True)
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--batch-size', dest='batch_size', type=int)
    parser.add_argument('--lr', type=float)
    parser.add_argument('--name')
    parser.add_argument('--fraction', type=float, default=1.0,
                        help='Chỉ dùng một phần video train/val (để chạy thử).')
    # Đổi thư mục khi train ở máy khác (Kaggle: dữ liệu ở /kaggle/input)
    parser.add_argument('--data-root', dest='data_root')
    parser.add_argument('--index-dir', dest='index_dir')
    parser.add_argument('--num-workers', dest='num_workers', type=int)
    parser.add_argument('--runs-dir', default='runs')
    parser.add_argument('--mouth-boxes', dest='mouth_boxes',
                        help='csv khung miệng (thay cho `mouth_boxes` trong config, vd trên Kaggle).')
    parser.add_argument('--init', help='Checkpoint khởi tạo để fine-tune (thay cho `init` trong config, '
                        'vd đường dẫn trong /kaggle/input).')
    parser.add_argument('--resume', action='store_true',
                        help='Train tiếp từ epoch cuối đã xong (last.pt của run cùng tên).')
    parser.add_argument('--max-hours', dest='max_hours', type=float,
                        help='Dừng sau epoch nếu epoch kế tiếp sẽ vượt mốc này '
                             '(Kaggle ngắt phiên ở 12 giờ); train tiếp bằng --resume.')
    args = parser.parse_args()
    t_start = time.time()
    cfg = load_config(args)
    seed_everything(cfg['seed'])

    run_dir = os.path.join(args.runs_dir, cfg['name'])
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, 'config.yaml'), 'w', encoding='utf-8') as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

    train_ds = FaceSegDataset(split_sources(cfg, 'train'), None,
                              train_transform(cfg['image_size']),
                              fraction=cfg['fraction'], seed=cfg['seed'],
                              sbi_prob=cfg.get('sbi_prob', 0.0),
                              mouth=mouth_boxes(cfg, train=True))
    per_epoch = cfg.get('samples_per_epoch')
    if per_epoch:   # chạy thử với --fraction thì epoch cũng ngắn theo
        per_epoch = max(1, round(per_epoch * cfg['fraction']))
    sampler = balanced_sampler(train_ds, per_epoch, seed=cfg['seed'],
                               method_weights=cfg.get('method_weights'))
    train_loader = DataLoader(train_ds, batch_size=cfg['batch_size'],
                              sampler=sampler, num_workers=cfg['num_workers'],
                              pin_memory=True, drop_last=True,
                              persistent_workers=cfg['num_workers'] > 0)
    val_loader = eval_loader(cfg, 'val', cfg['fraction'])
    print('train {} frames ({} samples/epoch), val {} frames'.format(
        len(train_ds), len(sampler), len(val_loader.dataset)))

    device = torch.device('cuda')
    multitask = cfg.get('multitask', False)
    edge_weight = cfg.get('edge_weight', 0.0)
    model = build_model(cfg['arch'], cfg['encoder'], multitask=multitask,
                        cnn_branch=cfg.get('cnn_branch'), edge_head=edge_weight > 0,
                        freq_branch=cfg.get('freq_branch'),
                        cls_pool=cfg.get('cls_pool', 'gap'),
                        mouth_branch=cfg.get('mouth_branch')).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'],
                                  weight_decay=cfg['weight_decay'])
    steps = cfg['epochs'] * len(train_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg['lr'], total_steps=steps, pct_start=0.05)
    # Dice bù việc pixel giả ít hơn nhiều pixel thật; BCE giữ ổn định trên mặt thật
    bce = torch.nn.BCEWithLogitsLoss()
    dice = smp.losses.DiceLoss('binary', from_logits=True)
    topk_weight = cfg.get('real_topk_weight', 0.0)
    scaler = torch.amp.GradScaler()
    writer = SummaryWriter(run_dir)

    best_score, step, start = -1.0, 0, 1
    last_path = os.path.join(run_dir, 'last.pt')
    if args.resume:
        last = torch.load(last_path, map_location=device, weights_only=False)
        if 'optimizer' not in last:
            raise SystemExit(last_path + ' lưu bằng bản train.py cũ, không có trạng thái '
                             'optimizer nên không train tiếp được.')
        model.load_state_dict(last['model'])
        optimizer.load_state_dict(last['optimizer'])
        scheduler.load_state_dict(last['scheduler'])
        scaler.load_state_dict(last['scaler'])
        best_score, step, start = last['best_score'], last['step'], last['epoch'] + 1
        print('train tiếp từ epoch {} (best val score {:.4f})'.format(start, best_score))
    elif cfg.get('init'):
        # fine-tune: chỉ lấy trọng số, optimizer và lịch lr bắt đầu mới
        model.load_state_dict(torch.load(cfg['init'], map_location=device,
                                         weights_only=False)['model'])
        print('khởi tạo từ', cfg['init'])
    for epoch in range(start, cfg['epochs'] + 1):
        model.train()
        t0, running = time.time(), 0.0
        bar = tqdm(train_loader, desc='epoch {}/{}'.format(epoch, cfg['epochs']))
        for x, y, label, method in bar:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.autocast('cuda', dtype=torch.float16):
                out = model(x, with_cls=multitask, with_edge=edge_weight > 0)
            out = out if isinstance(out, tuple) else (out,)
            logits = out[0].float()
            loss = (cfg['bce_weight'] * bce(logits, y)
                    + cfg['dice_weight'] * dice(logits, y))
            if multitask:
                # nhãn lớp = chỉ số phương pháp: 0 Real, 1-4 bốn phương pháp FF++. Video thật DFD
                # (actors) tính là Real; ảnh giả không thuộc 4 phương pháp (DFD, SBI) không tính
                # loss 5 lớp, chỉ học mask và đầu thật/giả
                n_cls = out[2].shape[1]
                target = torch.where(method == ACTORS, 0, method).to(device)
                target[target >= n_cls] = -100
                ce = F.cross_entropy(out[2].float(), target, ignore_index=-100, reduction='sum') \
                    / (target >= 0).sum().clamp(min=1)
                loss = (loss + cfg['bin_weight'] * F.binary_cross_entropy_with_logits(
                            out[1].float(), label.to(device).float())
                        + cfg['cls_weight'] * ce)
            if edge_weight:
                # nhãn biên = dilate(mask) - erode(mask); pixel biên chỉ vài %, nên BCE có
                # trọng số pos_weight = số pixel nền / số pixel biên của batch
                k = cfg.get('edge_kernel', 5)
                edge = F.max_pool2d(y, k, 1, k // 2) + F.max_pool2d(-y, k, 1, k // 2)
                pos = edge.sum().clamp(min=1)
                loss = loss + edge_weight * F.binary_cross_entropy_with_logits(
                    out[-1].float(), edge, pos_weight=(edge.numel() - pos) / pos)
            real = (label == 0).to(device)   # ảnh SBI có nhãn 1 nên không tính
            if topk_weight and real.any():
                # BCE trung bình mọi pixel gần như không phạt một mảng nhỏ tô nhầm trên mặt
                # thật, dù mảng > 1% diện tích đã là báo nhầm: phạt riêng 1% pixel cao nhất
                top = logits[real].flatten(1).topk(logits[0].numel() // 100, dim=1).values
                loss = loss + topk_weight * F.softplus(top).mean()   # = BCE với nhãn 0
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if cfg.get('grad_clip'):   # Swin dễ mất ổn định lúc đầu (KE_HOACH.md mục 12)
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_clip'])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            running = 0.98 * running + 0.02 * loss.item() if step > 1 \
                else loss.item()
            if step % 50 == 0:
                writer.add_scalar('train/loss', running, step)
                writer.add_scalar('train/lr', scheduler.get_last_lr()[0], step)
                bar.set_postfix(loss='{:.4f}'.format(running))

        summary = run_eval(model, val_loader, device, cfg['threshold'],
                           desc='val')
        fake, real = summary.get('fake_all', {}), summary.get('real_all', {})
        for k in ('iou', 'dice', 'f1', 'auc'):
            if k in fake:
                writer.add_scalar('val/' + k, fake[k], epoch)
        if 'false_alarm' in real:
            writer.add_scalar('val/false_alarm', real['false_alarm'], epoch)
        for k, v in summary.get('cls', {}).get('frame', {}).items():
            if k in ('bin_acc', 'bin_auc', 'cls_acc', 'cls_f1_macro'):
                writer.add_scalar('val/' + k, v, epoch)
        print('epoch {} done in {:.0f} min, loss {:.4f}'.format(
            epoch, (time.time() - t0) / 60, running))
        print(format_table(summary))
        if 'cls' in summary:
            print(format_cls(summary['cls']))

        # Chỉ IoU thì mô hình "tô cả khuôn mặt" cũng điểm cao (mask Face2Face,
        # NeuralTextures phủ gần cả mặt), nên chọn theo trung bình IoU ảnh giả
        # và tỉ lệ ảnh thật không bị báo nhầm.
        score = (fake.get('iou', 0) + 1 - real.get('false_alarm', 1)) / 2
        if cfg.get('select_by') == 'cls':   # C1: chọn theo accuracy cân bằng thật/giả trên val
            c = summary['cls']['frame']
            score = (c['bin_recall'] + c['bin_real_recall']) / 2
        writer.add_scalar('val/score', score, epoch)
        ckpt = {'model': model.state_dict(), 'cfg': cfg, 'epoch': epoch,
                'val': summary, 'score': score}
        if score > best_score:
            best_score = score
            torch.save(ckpt, os.path.join(run_dir, 'best.pt'))
            print('new best val score {:.4f}'.format(best_score))
        # last.pt kèm trạng thái optimizer/scheduler để --resume; ghi file tạm rồi đổi
        # tên, nên dừng giữa lúc lưu cũng không làm hỏng last.pt cũ
        torch.save(dict(ckpt, optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(),
                        best_score=best_score, step=step), last_path + '.tmp')
        os.replace(last_path + '.tmp', last_path)
        with open(os.path.join(run_dir, 'history.jsonl'), 'a',
                  encoding='utf-8') as f:
            f.write(json.dumps({'epoch': epoch, 'loss': running,
                                'score': score, 'val': summary}) + '\n')
        if args.max_hours and epoch < cfg['epochs'] and \
                time.time() + (time.time() - t0) - t_start > args.max_hours * 3600:
            print('dừng sau epoch {} cho kịp giờ; train tiếp bằng --resume'.format(epoch))
            break
    writer.close()


if __name__ == '__main__':
    main()
