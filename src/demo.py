"""Demo Gradio: tải video lên; mô hình kết luận thật/giả và tô vùng mặt bị chỉnh sửa.

Chạy: python src/demo.py   rồi mở http://127.0.0.1:7860
Mỗi frame được cắt mặt giống hệt lúc train (RetinaFace, nới khung 1,3 lần, xem
preprocess.py). Kết luận cả video = trung bình xác suất giả của đầu phân loại trên các
frame có mặt chính diện (|yaw| < ~30°, preprocess.FRONTAL_RATIO), ngưỡng 0,5: như cách tính
mức video của evaluate.py trên dữ liệu đã cắt theo đoạn chính diện, nên bảng độ tin cậy
(đọc từ runs/<mô hình>/eval_*.json) gần khớp với cách demo kết luận.
Mặc định là cách 1 (src/mouth_model.py): xác suất giả = trung bình b1_dfd_even (cả mặt) và mô hình
miệng runs/mouth_even (đều train trên 32 khung cách đều; khung miệng MediaPipe trên ảnh mặt 224, như
lúc train), cả hai chấm gốc + lật, ngưỡng 0,610 chọn trên val; tô vùng dùng b1_diff.
"""
import glob
import json
import os
import tempfile
from html import escape
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd
import timm
import torch
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter1d

import face_landmarks
import gradcam as gcam
import mouth_model
import preprocess
from dataset import eval_transform
from evaluate import load_checkpoint

MAX_FRAMES = 300       # video dài hơn thì lấy cách đều 300 frame
SCALE = 1.3            # giống lúc tiền xử lý dữ liệu train
SMOOTH = 5             # số frame lấy trung bình xác suất
COLOR = (36, 35, 180)  # BGR, đỏ #b42318 (cùng màu chữ "Giả mạo" ở ô kết luận): phủ vùng dự đoán
GREEN = (71, 118, 6)   # BGR, xanh #067647 của "Thật"
GREY = (150, 150, 150)
INK = (40, 24, 16)     # BGR, nền nhãn chữ trên video (#101828)
CLASS_NAMES = ['Thật', 'Deepfakes', 'Face2Face', 'FaceSwap', 'NeuralTextures']
# 13/12: b1_dfd (ngưỡng 0,657) → b1_dfd_even (32 khung cách đều): Celeb-DF, DFD tốt hơn
FACE_RUN = 'b1_dfd_even'
FUSION = f'{FACE_RUN}+mouth_even'  # cách 1: mô hình mặt + mô hình miệng (runs/<FACE_RUN>/demo_fusion.json)
DEFAULT_RUN = FUSION
SEG_RUN = 'b1_diff'      # cách 1 lấy vùng tô từ mô hình này (nếu đã có runs/b1_diff/best.pt)
# 27/11: runs/mouth (FF++ 4×8 khung liên tiếp, ngưỡng 0,671) → runs/mouth_even (32 khung cách đều)
MOUTH_RUN = 'runs/mouth_even'
FUSION_THR = 0.610      # chọn trên FF++ val c23 + c40, mặt và miệng đều chấm gốc + lật (src/mouth_fusion.py, cách B)
TIMELINE_COLORS = ('#4c78a8', '#f58518', '#e45756', '#72b7b2', '#54a24b')
# thí nghiệm trung gian, không đưa lên demo (vẫn xem được số trên trang kết quả)
HIDDEN = {'b1_diff', 'b1_diff2', 'b1_diff30', 'b1_multitask', 'b1_nt', 'b2_mix', 'b3_mix', 'b3_mix_e30', 'b4_mix'}
MOUTH_MEDIAN =(71.4, 118.5, 152.3, 198.4)   # khung miệng trung vị (ảnh 224) khi MediaPipe không thấy mặt
# vị trí khung (x1,y1,x2,y2) trong hàng face_landmarks.analyse: yaw,pitch,roll, miệng, mắt trái, mắt phải, mũi
REGION_COLS = {'miệng': [3], 'mắt': [7, 11], 'mũi': [15]}
PANEL_TITLES = ['Ảnh khuôn mặt', 'Mức nghi ngờ từng điểm', 'Vùng nghi bị sửa', 'Chỗ mô hình để ý']
CAM_FRAMES = 32        # số khung (cách đều, chính diện) tính Grad-CAM để giải thích
OUT_SIDE = 960         # cạnh dài tối đa của video kết quả: VP8 của OpenCV ~380 ms/khung ở 1080p, ~120 ms ở 960×540
FF = 'data/FaceForensics'
EXAMPLES = [p for p in [f'{FF}/original_sequences/youtube/c23/videos/953.mp4'] + [
    f'{FF}/manipulated_sequences/{m}/c23/videos/953_974.mp4'
    for m in CLASS_NAMES[1:]] + [   # DFD: diễn viên 02, 07 thuộc nhóm test (temporal.dfd_part)
    f'{FF}/original_sequences/actors/c23/videos/02__kitchen_pan.mp4',
    f'{FF}/manipulated_sequences/DeepFakeDetection/c23/videos/02_07__kitchen_pan__34PVT42V.mp4']
    if os.path.isfile(p)]   # video thuộc tập test, mô hình chưa thấy
EXAMPLE_NAMES = {'youtube': 'Thật', 'actors': 'DFD thật', 'DeepFakeDetection': 'DFD giả'}


def list_models():
    """Chỉ các run có đầu phân loại (multitask), nhãn lấy từ results/models.json."""
    try:
        with open('results/models.json', encoding='utf-8') as f:
            labels = {r['model']: r['label'] for r in json.load(f)}
    except OSError:
        labels = {}
    out = {}
    for p in sorted(glob.glob('runs/*/best.pt')):
        run = os.path.basename(os.path.dirname(p))
        cfg_path = os.path.join(os.path.dirname(p), 'config.yaml')
        if 'smoke' in run or run in HIDDEN or not os.path.isfile(cfg_path):
            continue
        with open(cfg_path, encoding='utf-8') as f:
            c = yaml.safe_load(f)
        if not c.get('multitask') or c.get('mouth_branch'):   # cách 2 cần ảnh 6 kênh: demo chưa hỗ trợ
            continue
        if c.get('cls_pool', 'gap') != 'gap':   # checkpoint cũ dùng đầu phân loại khác
            continue
        if run not in labels:   # chưa có trong bảng kết quả: thường là run đang train dở
            with open(os.path.join(os.path.dirname(p), 'history.jsonl'), encoding='utf-8') as f:
                labels[run] = f'{run} (đang train, đã {sum(1 for _ in f)} epoch)'
        out[f'{labels[run]}  [{run}]'] = run
    if os.path.isfile(f'{MOUTH_RUN}/best.pt') and FACE_RUN in out.values():
        out['Cách 1: cả khuôn mặt + vùng miệng (mặc định)'] = FUSION
    # mô hình mặc định đứng đầu danh sách
    return dict(sorted(out.items(), key=lambda kv: kv[1] != DEFAULT_RUN))


MODELS = list_models()
DEMO_MODEL_LABELS = {
    FUSION: 'Khuôn mặt + vùng miệng (khuyến nghị)',
    FACE_RUN: 'Chỉ khuôn mặt',
}
DEMO_CHOICES = [(DEMO_MODEL_LABELS[run], label) for label, run in MODELS.items() if run in DEMO_MODEL_LABELS]
if not DEMO_CHOICES and MODELS:
    # Cho phép dùng bản B1 + DFD cũ khi chưa có checkpoint của mô hình mới.
    fallback = next((label for label, run in MODELS.items() if run == 'b1_dfd'), next(iter(MODELS)))
    DEMO_CHOICES = [(fallback, fallback)]
_models = {}


def get_model(run):
    """Nạp (và giữ trong bộ nhớ) mô hình của `run`; FUSION nạp thêm mô hình miệng và MediaPipe.
    Trả về (model, cfg, checkpoint, device) của mô hình mặt."""
    if run == FUSION:
        if 'mouth' not in _models:
            m = timm.create_model('efficientnet_b0', pretrained=False, num_classes=1)
            m.load_state_dict(torch.load(f'{MOUTH_RUN}/best.pt', map_location='cpu', weights_only=False)['model'])
            _models['mouth'] = m.to(get_model(FACE_RUN)[3]).eval()
            face_landmarks.init()
        return get_model(FACE_RUN)
    if run not in _models:
        _models[run] = load_checkpoint(f'runs/{run}/best.pt')
    if preprocess._detector is None:
        preprocess.init_worker(0)
    return _models[run]


@torch.no_grad()
def mouth_probs(crops, device):
    """Xác suất giả của mô hình miệng cho từng ảnh mặt 224 (BGR): cắt miệng như
    mouth_model.load_rows (khung MediaPipe nới 1,6 lần, phóng lên 128), trung bình ảnh gốc và ảnh lật ngang.
    Trả thêm hàng điểm mốc MediaPipe mỗi ảnh (None nếu không thấy mặt) để giải thích theo vùng."""
    tf = mouth_model.Mouths([], False).tf
    xs, rows = [], []
    for c in crops:
        rgb = cv2.cvtColor(c, cv2.COLOR_BGR2RGB)
        row, _ = face_landmarks.analyse(rgb)
        rows.append(row)
        x1, y1, x2, y2 = row[3:7] if row else MOUTH_MEDIAN
        side = mouth_model.PAD * max(x2 - x1, y2 - y1)
        box = (round((x1 + x2 - side) / 2), round((y1 + y2 - side) / 2), round(side))
        xs.append(tf(image=preprocess.cut_square(rgb, box, mouth_model.SIZE, cv2.INTER_CUBIC))['image'])
    out = []
    for k in range(0, len(xs), 64):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            x = torch.stack(xs[k:k + 64]).to(device)
            # gốc + lật ngang, như cách B của mouth_fusion.py
            out.append((torch.sigmoid(_models['mouth'](x).float()[:, 0])
                        + torch.sigmoid(_models['mouth'](torch.flip(x, dims=[3])).float()[:, 0])) / 2)
    return torch.cat(out).cpu().numpy(), rows


def gradcam_maps(crops, model, device, size):
    """Grad-CAM của đầu phân loại (src/gradcam.py) cho các ảnh mặt BGR: (N,size,size) trong [0,1],
    chuẩn hoá theo từng ảnh. Chỉ đúng với mô hình GAP + 1 lớp tuyến tính (B1)."""
    tf = eval_transform(size)
    out = []
    for k in range(0, len(crops), 8):
        x = torch.stack([tf(image=cv2.cvtColor(c, cv2.COLOR_BGR2RGB))['image']
                         for c in crops[k:k + 8]]).to(device)
        out.append(gcam.gradcam(model, x)[1].cpu().numpy())
    return np.concatenate(out)


def region_focus(maps, rows):
    """Phần khối lượng bản đồ rơi vào khung miệng / mắt / mũi (MediaPipe) chia cho diện tích khung,
    trung bình các ảnh có điểm mốc: > 1 = tập trung hơn mức rải đều (cách đo của src/gradcam.py)."""
    acc = {name: [] for name in REGION_COLS}
    for m, row in zip(maps, rows):
        if row is None or m.sum() <= 0:
            continue
        mass = m / m.sum()
        h, w = m.shape
        for name, starts in REGION_COLS.items():
            v = []
            for s in starts:
                x1, y1, x2, y2 = (int(round(c)) for c in row[s:s + 4])
                x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, w), min(y2, h)
                area = max(x2 - x1, 0) * max(y2 - y1, 0) / (h * w)
                if area:
                    v.append(mass[y1:y2, x1:x2].sum() / area)
            if v:
                acc[name].append(np.mean(v))
    return {name: float(np.mean(v)) for name, v in acc.items() if v}


def longest_run(t, over):
    """(giây bắt đầu, giây kết thúc, số khung) của đoạn liên tiếp dài nhất có over=True, hoặc None."""
    best, start = None, None
    for j, o in enumerate(list(over) + [False]):
        if o and start is None:
            start = j
        elif not o and start is not None:
            if best is None or j - start > best[2]:
                best = (t[start], t[j - 1], j - start)
            start = None
    return best


def vn(x, d=1):
    """Số kiểu Việt Nam: dấu phẩy thập phân (như trong báo cáo)."""
    return f'{x:.{d}f}'.replace('.', ',')


def pct(p, d=1):
    """Phần trăm kiểu Việt Nam, vd 0.257 → "25,7%"."""
    return vn(100 * p, d) + '%'


def points(p, cut):
    """Điểm nghi giả /100, một chữ số thập phân; thêm chữ số khi làm tròn trùng ngưỡng
    (tránh hiện 65,7 điểm, ngưỡng 65,7 mà kết luận thật)."""
    d = 1 if vn(100 * p) != vn(100 * cut) or p == cut else 2
    return vn(100 * p, d)


def focus_text(focus):
    """Chuỗi vùng mặt xếp theo mức chú ý giảm dần, vd "miệng 2,1×, mắt 1,3×"."""
    order = sorted(focus.items(), key=lambda kv: -kv[1])
    return ', '.join(f'{n} {vn(v)}×' for n, v in order)


def main_region(focus):
    """Tên vùng nổi bật nhất; hai vùng đầu chênh < 0,3× thì gộp (Grad-CAM 7×7 thô: ô mũi lấn sang miệng)."""
    (a, va), *rest = sorted(focus.items(), key=lambda kv: -kv[1])
    if rest and va - rest[0][1] < 0.3:
        b = rest[0][0]
        return 'giữa mặt (mũi – miệng)' if {a, b} == {'mũi', 'miệng'} else f'{a} và {b}'
    return a


def certainty(p, cut):
    """Mức chắc chắn bằng chữ theo khoảng cách từ điểm p tới ngưỡng cut."""
    d = abs(p - cut)
    return 'gần ngưỡng, kém chắc chắn' if d < 0.10 else 'khá chắc chắn' if d < 0.25 else 'rất chắc chắn'


def tenths(frac):
    """Tỉ lệ bằng chữ làm tròn tới phần mười: "không có", "dưới 1/10", "khoảng 3/10", "tất cả"."""
    n = int(round(10 * frac))
    return ('không có' if frac == 0 else 'dưới 1/10' if n == 0 else 'tất cả' if frac == 1
            else f'khoảng {n}/10')


def explain(is_fake, video_fake, cut, t, over, face_v, mouth_v, cam_focus, seg_focus, seg_area):
    """(tóm tắt dễ hiểu, chi tiết kỹ thuật) ghép từ số liệu của chính các mô hình (không dùng mô hình sinh chữ)."""
    run = longest_run(t, over)
    span = None if run is None else f'giây {int(run[0])}–{int(np.ceil(run[1]))}'
    # kết luận và điểm đã ở ô kết luận phía trên, ở đây chỉ giải thích vì sao
    pts = lambda p: points(p, cut)
    say = []
    if face_v is not None:   # cách 1: hai "người chấm"
        d = mouth_v - face_v
        say.append(f'**Hai người chấm:** mô hình nhìn cả khuôn mặt cho **{pts(face_v)}** điểm, '
                   f'mô hình chỉ nhìn vùng miệng cho **{pts(mouth_v)}** điểm; kết quả là trung bình hai bên.')
        if is_fake:
            say.append('**Dấu hiệu rõ nhất ở:** ' + (
                '**vùng miệng** (mô hình nhìn miệng nghi ngờ hơn hẳn).' if d >= 0.15 else
                '**toàn khuôn mặt** (mô hình nhìn cả mặt nghi ngờ hơn hẳn).' if d <= -0.15 else
                'cả khuôn mặt lẫn vùng miệng (hai mô hình đồng ý với nhau).'))
    if is_fake and seg_focus:
        say.append(f'**Chỗ nghi bị sửa:** quanh **{main_region(seg_focus)}**, đã tô đỏ trên video.')
    if is_fake:
        say.append(f'**Bao nhiêu khung bị nghi:** {tenths(over.mean())} khung hình thấy rõ mặt'
                   + (f'; rõ nhất ở **{span}**.' if span else '.'))
    elif span is None:
        say.append('**Bao nhiêu khung bị nghi:** không khung nào.')
    else:
        say.append(f'**Bao nhiêu khung bị nghi:** {tenths(over.mean())} khung, dài nhất ở **{span}**; chưa đủ để '
                   'kết luận cả video giả. Nếu nghi video chỉ bị ghép một đoạn, xem tab *Theo thời gian*.')
    summary = ('\n'.join(f'- {s}' for s in say) +
               '\n\nXem tận mắt ở video phía trên và các tab *Khung hình tiêu biểu*, *Theo thời gian*; '
               'màu sắc nghĩa là gì xem mục **Cách đọc kết quả**.')

    detail = [f'- Xác suất giả trung bình {pct(video_fake)} {"≥" if is_fake else "<"} ngưỡng {pct(cut)} '
              f'(ngưỡng chọn trên tập val); {int(over.sum())}/{len(over)} khung mặt chính diện vượt ngưỡng.']
    if run is not None:
        detail.append(f'- Đoạn vượt ngưỡng liên tục dài nhất: giây {vn(run[0])}–{vn(run[1])} ({run[2]} khung).')
    if face_v is not None:
        detail.append(f'- Mô hình cả mặt ({FACE_RUN}, chấm ảnh gốc + ảnh lật): {pct(face_v)} · mô hình vùng miệng '
                      f'(EfficientNet-B0, ảnh gốc + ảnh lật): {pct(mouth_v)}; kết luận lấy trung bình hai bên.')
    if cam_focus:
        detail.append(f'- Grad-CAM của mô hình mặt{" (các khung bị cho là giả)" if is_fake else ""}: '
                      f'để ý nhiều nhất ở **{main_region(cam_focus)}** ({focus_text(cam_focus)}; 1× = rải đều '
                      'cả mặt). Lưới 7×7, mỗi ô ~32 px nên chỉ cho biết vùng rộng.')
    elif cam_focus is not None:   # bản đồ toàn 0: không ô nào làm tăng logit "giả"
        detail.append('- Grad-CAM: không vùng nào trên mặt đẩy xác suất giả lên.')
    if seg_focus:
        detail.append(f'- Vùng tô (b1_diff, học từ pixel thực sự bị sửa) chiếm trung bình {pct(seg_area, 0)} ảnh mặt '
                      f'ở các khung được tô; mật độ theo vùng: {focus_text(seg_focus)}.')
    detail.append('\nGiải thích lấy từ số liệu của chính mô hình: cho biết mô hình dựa vào đâu, không chứng '
                  'minh vùng đó chắc chắn bị sửa.')
    return summary, '\n'.join(detail)


def read_video(path):
    """Đọc tối đa MAX_FRAMES khung cách đều của video. Trả về (danh sách khung BGR, fps sau khi lấy thưa)."""
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, -(-total // MAX_FRAMES))   # làm tròn lên
    frames, i = [], 0
    while len(frames) < MAX_FRAMES and cap.grab():
        if i % step == 0:
            frames.append(cap.retrieve()[1])
        i += 1
    cap.release()
    return frames, fps / step


def face_square(box, shape):
    """Khung cắt mặt như dữ liệu train mới (clips_ff, clips_dfd): nới 1,3 lần rồi dịch vào
    trong frame để không có dải đen."""
    return preprocess.inside(preprocess.crop_box(box, SCALE), shape[1], shape[0])


def paste_back(prob, box, shape):
    """Ngược với face_square: phóng xác suất của ảnh mặt về khung mặt trên frame gốc."""
    l, t, side = face_square(box, shape)
    h, w = shape[:2]
    full = np.zeros((h, w), np.float32)
    p = cv2.resize(prob, (side, side))
    x1, y1, x2, y2 = max(l, 0), max(t, 0), min(l + side, w), min(t + side, h)
    if x2 > x1 and y2 > y1:
        full[y1:y2, x1:x2] = p[y1 - t:y2 - t, x1 - l:x2 - l]
    return full


@torch.no_grad()
def predict(crops, model, device, size):
    """Mask xác suất (N,H,W), xác suất giả (N,) và xác suất 5 lớp (N,5) cho từng ảnh mặt.
    Mỗi ảnh chấm 2 lần (gốc và lật ngang) rồi lấy trung bình, như lúc chọn ngưỡng
    (runs/<mô hình>/tta_median.csv)."""
    tf = eval_transform(size)
    masks, fake, cls = [], [], []
    for k in range(0, len(crops), 32):
        x = torch.stack([tf(image=cv2.cvtColor(c, cv2.COLOR_BGR2RGB))['image']
                         for c in crops[k:k + 32]]).to(device)
        seg_p = b_p = c_p = 0
        for flip in (False, True):
            with torch.autocast(device.type, dtype=torch.float16,
                                enabled=device.type == 'cuda'):
                seg, b, c = model(torch.flip(x, dims=[3]) if flip else x, with_cls=True)
            seg = torch.sigmoid(seg.float())[:, 0]
            seg_p = seg_p + (torch.flip(seg, dims=[2]) if flip else seg) / 2   # lật mask về chỗ cũ
            b_p = b_p + torch.sigmoid(b.float()) / 2
            c_p = c_p + torch.softmax(c.float(), 1) / 2
        masks.append(seg_p.cpu().numpy())
        fake.append(b_p.cpu().numpy())
        cls.append(c_p.cpu().numpy())
    return np.concatenate(masks), np.concatenate(fake), np.concatenate(cls)


def select_face(faces, frame_width, center_only):
    """Chọn một mặt đã phát hiện hoặc trả về None nếu không có mặt phù hợp."""
    if center_only:
        center = frame_width / 2

        def distance_from_center(face):
            box, _ = face
            return abs((box[0] + box[2]) / 2 - center)

        # Tâm khuôn mặt phải nằm trong một phần ba giữa khung hình.
        candidates = (face for face in faces if distance_from_center(face) <= frame_width / 6)
        return min(candidates, default=None, key=distance_from_center)

    return max(faces, default=None, key=lambda face: (face[0][2] - face[0][0]) * (face[0][3] - face[0][1]))


def run(video, model_label, cascade, frontal_only=True, progress=gr.Progress(), center_only=False):
    """Xử lý một video cho giao diện: phát hiện mặt, chấm từng khung, tô vùng, kết luận cả video,
    và dựng video kết quả, bảng, ảnh mẫu cho các ô đầu ra của Gradio."""
    if not video:
        raise gr.Error('Hãy tải lên một video hoặc chọn một video mẫu.')
    run_name = MODELS.get(model_label)
    if run_name is None:
        raise gr.Error('Hãy chọn một mô hình có sẵn để phân tích.')
    model, cfg, _, device = get_model(run_name)
    size, thr = cfg['image_size'], cfg['threshold']
    progress(0, desc='Đọc video')
    frames, fps = read_video(video)
    if not frames:
        raise gr.Error('Không đọc được video.')
    progress(0.15, desc='Phát hiện khuôn mặt')
    boxes, ratio = [], []
    missing_face = 'Không thấy mặt ở giữa' if center_only else 'Không thấy mặt'
    for k in range(0, len(frames), 32):
        batch = frames[k:k + 32]
        for frame, faces in zip(batch, preprocess.detect_faces(batch, with_kps=True)):
            selected = select_face(faces, frame.shape[1], center_only)
            if selected is None:
                boxes.append(None)
                ratio.append(np.inf)
            else:
                box, landmarks = selected
                boxes.append(box)
                ratio.append(preprocess.yaw_ratio(landmarks))
    found = [i for i, b in enumerate(boxes) if b is not None]
    if not found:
        if center_only:
            raise gr.Error('Không tìm thấy khuôn mặt ở vùng giữa video.')
        raise gr.Error('Không tìm thấy khuôn mặt nào trong video.')
    # Chỉ khung mặt chính diện (|yaw| < ~30°, cùng ngưỡng lọc DFD lúc train) được tính vào kết
    # luận và chọn làm khung tiêu biểu: mặt nghiêng, quay lưng (RetinaFace có thể nhận nhầm
    # gáy là mặt) cho xác suất không đáng tin. Không khung nào đạt thì lấy khung ít nghiêng nhất.
    r = np.array([ratio[i] for i in found])
    frontal = r < preprocess.FRONTAL_RATIO if frontal_only else np.ones(len(r), bool)
    if not frontal.any():
        frontal = r == r.min()
    progress(0.45, desc='Mô hình dự đoán')
    crops = [preprocess.cut_square(frames[i], face_square(boxes[i], frames[i].shape), size, None)
             for i in found]
    masks, fake, cls = predict(crops, model, device, size)
    cut, prob_name = 0.5, 'Điểm nghi giả (đầu phân loại)'
    face = mouth = rows = None
    if run_name == FUSION:
        progress(0.6, desc='Mô hình vùng miệng')
        mouth, rows = mouth_probs(crops, device)
        face = fake
        fake = (face + mouth) / 2
        cut, prob_name = FUSION_THR, 'Điểm nghi giả (trung bình mặt + miệng)'
        if os.path.isfile(f'runs/{SEG_RUN}/best.pt'):
            # vùng tô lấy từ b1_diff (học mask chênh lệch): mask FF++ của NeuralTextures/Face2Face
            # phủ cả mặt nên FACE_RUN tô cả mặt; kết luận thật/giả vẫn theo cách 1 ở trên
            progress(0.7, desc='Mô hình tô vùng')
            masks = predict(crops, get_model(SEG_RUN)[0], device, size)[0]
    # kết luận dùng xác suất gốc (như evaluate.py); hiển thị dùng bản làm trơn 5 frame
    # để giảm nhấp nháy giữa các frame liền kề
    video_fake = float(fake[frontal].mean())
    is_fake = video_fake >= cut
    masks_s = uniform_filter1d(masks, SMOOTH, axis=0, mode='nearest')
    fake_s = uniform_filter1d(fake, SMOOTH, mode='nearest')

    area = np.full(len(frames), np.nan)
    fake_t = np.full(len(frames), np.nan)
    out_path = os.path.join(tempfile.mkdtemp(), 'ket_qua.webm')
    h, w = frames[0].shape[:2]
    s = min(1.0, OUT_SIDE / max(h, w))   # chỉ thu nhỏ video hiển thị; mô hình đã cắt mặt từ khung gốc
    w, h = 2 * round(w * s / 2), 2 * round(h * s / 2)
    # OpenCV pip không ghi được H.264; VP8/WebM thì trình duyệt phát được
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'VP80'), fps, (w, h))
    idx = {i: k for k, i in enumerate(found)}
    for i, f in enumerate(progress.tqdm(frames, desc='Ghi video kết quả')):
        f = cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) if s < 1 else f.copy()
        if i in idx:
            k = idx[i]
            fake_t[i] = fake_s[k]
            # nối tầng: video kết luận thật, hoặc frame bị phân loại là thật, thì không tô;
            # frame mặt nghiêng không được tính vào kết luận nên cũng không tô
            show = not cascade or (is_fake and frontal[k] and fake_s[k] >= cut)
            area[i] = (masks_s[k] > thr).mean() if show else 0
            box = boxes[i] * s
            x1, y1, x2, y2 = box.astype(int)
            box_color = GREY if not frontal[k] else COLOR if fake_s[k] >= cut else GREEN
            if show:
                mask = paste_back(masks_s[k], box, f.shape) > thr
                f[mask] = (0.65 * f[mask] + 0.35 * np.array(COLOR)).astype(np.uint8)
                contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                               cv2.CHAIN_APPROX_SIMPLE)
                cv2.drawContours(f, contours, -1, COLOR, 2, cv2.LINE_AA)
            cv2.rectangle(f, (x1, y1), (x2, y2), box_color, 2)
            # in điểm cho cả hai trường hợp: ngưỡng không phải 50
            text = 'Mặt nghiêng, bỏ qua' if not frontal[k] else '{} · {} điểm'.format(
                'Giả' if fake_s[k] >= cut else 'Thật', vn(100 * fake_s[k], 0))
            f = draw_tag(f, text, x1, y1, box_color)
        else:
            f = draw_tag(f, missing_face, 12, 12, GREY, above=False)
        writer.write(f)
    writer.release()

    t = np.arange(len(frames)) / fps
    series = [(prob_name, fake_t), (f'Ngưỡng kết luận ({vn(100 * cut)})', np.full(len(frames), cut)),
              ('Diện tích vùng tô (% ảnh mặt)', area)]
    if face is not None:   # tách đóng góp hai mô hình (làm trơn như đường chính)
        for name, p in ((f'Mô hình cả mặt ({FACE_RUN})', face), ('Mô hình vùng miệng', mouth)):
            v = np.full(len(frames), np.nan)
            v[found] = uniform_filter1d(p, SMOOTH, mode='nearest')
            series.append((name, v))
    df = pd.concat([pd.DataFrame({'Thời gian (giây)': t, 'Giá trị (%)': 100 * v, 'Chỉ số': name})
                    for name, v in series]).dropna()
    color_map = dict(zip((name for name, _ in series), TIMELINE_COLORS))
    legend_items = ''.join(
        f'<li><span style="background-color:{color_map[name]}" aria-hidden="true"></span>{escape(name)}</li>'
        for name in df['Chỉ số'].unique()
    )
    legend = f'<ul class="timeline-legend" aria-label="Chú thích màu biểu đồ">{legend_items}</ul>'

    fr = np.flatnonzero(frontal)
    gal = fr[pick_frames(fake_s[frontal])]
    # Grad-CAM: khung tiêu biểu + tối đa CAM_FRAMES khung chính diện cách đều (để đo vùng chú ý)
    cams = {}
    if model.multitask:
        progress(0.8, desc='Grad-CAM')
        ks = sorted(set(gal) | set(fr[np.linspace(0, len(fr) - 1, min(CAM_FRAMES, len(fr))).round().astype(int)]))
        cams = dict(zip(ks, gradcam_maps([crops[k] for k in ks], model, device, size)))
    cam_focus = seg_focus = seg_area = None
    if rows is not None and cams:
        # khung bị cho là giả nếu video giả (giải thích lý do "giả"), mọi khung đã tính nếu video thật
        ks = [k for k in cams if not is_fake or fake_s[k] >= cut] or list(cams)
        cam_focus = region_focus([cams[k] for k in ks], [rows[k] for k in ks])
    if rows is not None:
        painted = [k for k in fr if (not cascade or (is_fake and fake_s[k] >= cut)) and (masks_s[k] > thr).any()]
        if painted:
            seg_focus = region_focus([(masks_s[k] > thr).astype(np.float32) for k in painted],
                                     [rows[k] for k in painted])
            seg_area = float(np.mean([(masks_s[k] > thr).mean() for k in painted]))
    why, why_detail = explain(is_fake, video_fake, cut, t[found][frontal], fake_s[frontal] >= cut,
                  None if face is None else float(face[frontal].mean()),
                  None if mouth is None else float(mouth[frontal].mean()), cam_focus, seg_focus, seg_area)

    def caption(k):
        """Chú thích một ảnh mẫu: thời điểm, điểm nghi giả (mặt, miệng) và diện tích vùng tô."""
        s = 'Giây {} · {} điểm nghi giả'.format(vn(t[found[k]]), vn(100 * fake_s[k], 0))
        if face is not None:
            s += ' (mặt {} · miệng {})'.format(vn(100 * face[k], 0), vn(100 * mouth[k], 0))
        return s + ' · vùng tô {}'.format(pct(area[found[k]], 0))
    gallery = [(panel(crops[k], masks_s[k], thr, cams.get(k)), caption(k)) for k in gal]
    # Đầu 5 lớp không quyết định thật/giả (đầu nhị phân làm việc đó) và chưa học video giả
    # ngoài 4 kiểu FF++ (vd DFD: train.py bỏ loss 5 lớp của chúng), nên có thể nói "Thật" cho
    # video đã kết luận giả. Chỉ hiện khi kết luận giả, và chỉ so giữa 4 kiểu giả mạo.
    methods = cls[frontal].mean(0)[1:]
    methods = methods / max(float(methods.sum()), 1e-8)
    method_label = gr.update(
        visible=bool(is_fake),
        value={CLASS_NAMES[j + 1]: float(methods[j]) for j in range(len(methods))} if is_fake else None)
    face_count_label = 'khung có mặt ở giữa' if center_only else 'khung có mặt'
    stats = ('{} khung hình đã xử lý · {} {}, {} khung {}dùng để kết luận · '
             '{} số đó vượt ngưỡng {}').format(
        len(frames), len(found), face_count_label, int(frontal.sum()), 'mặt chính diện ' if frontal_only else '',
        pct(float((fake[frontal] >= cut).mean()), 0), vn(100 * cut))
    if run_name == FUSION:
        stats += ('\n\nĐiểm nghi giả = trung bình mô hình cả khuôn mặt ({}) và mô hình chỉ nhìn '
                  'vùng miệng; ngưỡng {} chọn trên tập val. Vùng tô đỏ do {} dự đoán.').format(
            FACE_RUN, vn(100 * cut),
            'b1_diff (học vùng thực sự bị sửa)' if os.path.isfile(f'runs/{SEG_RUN}/best.pt') else FACE_RUN)
    if is_fake:
        stats += ('\n\nKiểu giả mạo được hiển thị là kiểu **gần giống nhất** trong 4 kiểu của FF++; '
                  'deepfake từ nguồn khác (vd DFD) có thể không thuộc kiểu nào trong số đó.')
    return (
        verdict_card(video_fake, is_fake, cut, Path(video).name, DEMO_MODEL_LABELS.get(run_name, model_label)),
        why, why_detail, method_label, stats, gr.update(value=out_path, visible=True),
        gr.update(value=df, color_map=color_map), gallery, reliability(run_name),
        gr.update(value=legend, visible=True),
    )


def verdict_card(p, is_fake, cut, filename, model_label):
    """Thẻ kết luận cho video vừa được phân tích."""
    state, word = ('fake', 'Giả mạo') if is_fake else ('real', 'Thật')
    return f'''<div class="verdict-card {state}" role="status">
  <div class="verdict-source">
    <strong>{escape(filename)}</strong>
    <span>{escape(model_label)}</span>
  </div>
  <div class="verdict-readout">
    <div class="verdict-group">
      <span>Kết luận của mô hình</span>
      <strong class="verdict-word">{word}</strong>
      <span>{certainty(p, cut)}</span>
    </div>
    <div class="verdict-group verdict-score">
      <span>Điểm nghi giả</span>
      <div><strong>{points(p, cut)}</strong><span> / 100</span></div>
    </div>
  </div>
  <div class="verdict-scale" aria-hidden="true">
    <div class="verdict-fill" style="width:{100 * p:.1f}%"></div>
    <div class="verdict-threshold" style="left:{100 * cut:.1f}%"></div>
  </div>
  <div class="verdict-threshold-label">Ngưỡng kết luận <b>{vn(100 * cut)}</b>/100</div>
</div>'''


def reliability(run_name):
    """Bảng độ chính xác mức video của chính mô hình này trên các tập test."""
    if run_name == FUSION:
        with open(f'runs/{FACE_RUN}/demo_fusion.json', encoding='utf-8') as fh:
            d = json.load(fh)
        return '\n'.join([
            '| Tập kiểm tra | Nhận đúng video thật | Nhận đúng video giả | Độ chính xác cân bằng | AUC |',
            '| --- | --- | --- | --- | --- |',
            *[f"| {r['set']} | {pct(r['real'])} | {pct(r['fake'])} | {pct(r['bal'])} | {vn(r['auc'], 3)} |"
              for r in d['rows']],
            '', f'Cách 1 (mặt {FACE_RUN} + vùng miệng), ngưỡng '
                '{}. Học từ FF++ và một phần DFD; '
                'Celeb-DF chưa từng train. Video do AI tạo trọn vẹn, filter làm đẹp hoặc deepfake '
                'từ công cụ khác có thể bị bỏ sót hoặc kết luận sai.'.format(vn(100 * d['threshold']))])
    rows = []
    with open(f'runs/{run_name}/config.yaml', encoding='utf-8') as fh:
        c = yaml.safe_load(fh)   # train trên Kaggle: index_dir là /tmp/index, home_index_dir là bản ở máy
        with_dfd = 'index_b' in c.get('home_index_dir', c.get('index_dir', ''))
    # mô hình train có DFD: eval_dfd chỉ gồm 14 diễn viên test; mô hình cũ: eval_dfd là cả DFD,
    # eval_dfdtest là cùng 14 diễn viên đó (src/eval_dfdtest.py) để so sánh được
    dfd = (('DFD test (14 diễn viên chưa thấy khi train), c23', 'eval_dfd'),
           ('DFD test (14 diễn viên chưa thấy khi train), c40', 'eval_dfd_c40')) if with_dfd else (
          ('DFD toàn bộ, deepfake nguồn khác', 'eval_dfd'),
          ('DFD test (14 diễn viên), c23', 'eval_dfdtest'),
          ('DFD test (14 diễn viên), c40', 'eval_dfdtest_c40'))
    for name, f in (('FF++ test, nén nhẹ (c23)', 'eval_test'),
                    ('FF++ test, nén mạnh (c40)', 'eval_test_c40'), *dfd):
        try:
            with open(f'runs/{run_name}/{f}.json', encoding='utf-8') as fh:
                c = json.load(fh)['metrics']['cls']['video']
        except (OSError, KeyError):
            continue
        rr = c.get('bin_real_recall')
        # acc cân bằng = trung bình 2 recall; các tập test có nhiều video giả hơn thật (FF++ ~1:4, DFD ~1:8)
        bal = '–' if rr is None else pct((rr + c['bin_recall']) / 2)
        rows.append('| {} | {} | {} | {} | {} |'.format(
            name, '–' if rr is None else pct(rr), pct(c['bin_recall']), bal, pct(c['bin_acc'])))
    if not rows:
        return 'Chưa có kết quả đánh giá cho mô hình này (chạy `src/evaluate.py`).'
    return '\n'.join([
        '| Tập kiểm tra | Nhận đúng video thật | Nhận đúng video giả | Độ chính xác cân bằng '
        '| Độ chính xác |',
        '| --- | --- | --- | --- | --- |', *rows, '',
        ('Mô hình học từ FF++ (video tin tức, 4 kiểu ghép/sửa mặt) và một phần DFD (video '
         'diễn viên quay, ghép mặt). ' if with_dfd else
         'Mô hình học từ FF++ (video tin tức, 4 kiểu ghép/sửa mặt). ') +
        'Video do AI tạo trọn vẹn, filter làm đẹp hoặc deepfake từ công cụ khác có thể '
        'bị bỏ sót hoặc kết luận sai (xem các dòng DFD).'])


def pick_frames(score, n=6):
    """n frame cách đều, thay frame cuối bằng frame có xác suất giả cao nhất."""
    ks = list(np.linspace(0, len(score) - 1, n - 1).round().astype(int))
    ks.append(int(score.argmax()))
    return sorted(set(ks))


def panel(crop, prob, thr, cam=None):
    """Ảnh mặt | bản đồ xác suất từng pixel (thang cố định 0-1) | vùng vượt ngưỡng | Grad-CAM (nếu có)."""
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    size = rgb.shape[0]
    # trắng → đỏ (cùng màu vùng tô ở ô 3 và trên video), không dùng thang xanh của hình báo cáo
    heat = (255 - prob.clip(0, 1)[..., None] * (255 - np.array(COLOR[::-1]))).astype(np.uint8)
    # viền xám để ô toàn 0 (mặt thật) không trông như ảnh trống
    cv2.rectangle(heat, (0, 0), (size - 1, size - 1), (208, 213, 221), 2)
    over = rgb.copy()
    m = prob > thr
    over[m] = (0.65 * over[m] + 0.35 * np.array(COLOR[::-1])).astype(np.uint8)
    gap = np.full((size, 6, 3), 255, np.uint8)
    tiles = [rgb, heat, over] + ([cv2.cvtColor(gcam.overlay(crop, cam), cv2.COLOR_BGR2RGB)] if cam is not None else [])
    parts = [p for t in tiles for p in (gap, t)][1:]
    img = np.hstack(parts)
    # tiêu đề tiếng Việt trên từng ô (OpenCV không vẽ được chữ có dấu nên dùng PIL)
    head = Image.new('RGB', (img.shape[1], 26), 'white')
    d = ImageDraw.Draw(head)
    for i, title in enumerate(PANEL_TITLES[:len(tiles)]):
        d.text((i * (size + 6) + 2, 4), title, fill=(16, 24, 40), font=_font())
    return np.vstack([np.asarray(head), img])


def _font(size=15):
    """Font TrueType có dấu tiếng Việt (Segoe UI hoặc Arial); không có thì dùng font mặc định."""
    for name in ('segoeui.ttf', 'arial.ttf'):   # có dấu tiếng Việt
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def draw_tag(frame, text, x, y, color, above=True):
    """Nhãn chữ có dấu (OpenCV không vẽ được) trên nền tối, vạch màu bên trái: đọc được trên mọi ảnh."""
    h = frame.shape[0]
    font = _font(max(14, h // 40))
    img = Image.fromarray(frame[..., ::-1])
    d = ImageDraw.Draw(img)
    l, t, r, b = d.textbbox((0, 0), text, font=font)
    pad, bar = max(4, h // 160), max(3, h // 240)
    w_, h_ = r - l + 2 * pad + bar, b - t + 2 * pad
    x0 = min(max(int(x), 0), frame.shape[1] - w_)
    y0 = max(int(y) - h_ - 2, 0) if above else int(y)
    d.rectangle((x0, y0, x0 + w_, y0 + h_), fill=INK[::-1])
    d.rectangle((x0, y0, x0 + bar - 1, y0 + h_), fill=tuple(int(c) for c in color[::-1]))
    d.text((x0 + bar + pad - l, y0 + pad - t), text, font=font, fill=(255, 255, 255))
    return np.ascontiguousarray(np.asarray(img)[..., ::-1])


HOW_TO_READ = '''
**Điểm nghi giả (0–100).** Mô hình chấm từng khung hình xem giống video giả đến mức nào, rồi lấy trung
bình cả video. Vượt mức kết luận (ghi trong ô kết luận) thì video bị coi là giả. Điểm càng xa mức đó,
kết luận càng chắc.

**Video kết quả.**
- Khung **xanh lá**: khung hình này trông thật. Khung **đỏ**: trông giả. Khung **xám**: mặt quay nghiêng,
  không tính. Nhãn trên khung ghi điểm nghi giả của khung đó.
- Vùng **phủ đỏ** trên mặt: chỗ mô hình cho là đã bị chỉnh sửa.

**Tab "Theo thời gian".** Điểm nghi giả theo từng giây, đường ngang là ngưỡng kết luận. Đường vọt lên
trên ngưỡng ở một đoạn nghĩa là đoạn đó đáng ngờ, kể cả khi cả video được kết luận thật.

**Tab "Khung hình tiêu biểu".** Mỗi hàng là một khung hình, gồm 4 ô:
1. **Ảnh khuôn mặt** đã cắt ra.
2. **Mức nghi ngờ từng điểm ảnh**: trắng = bình thường, đỏ càng đậm = càng nghi bị sửa.
3. **Vùng nghi bị sửa**: những điểm đủ nghi ngờ được tô đỏ (giống trên video).
4. **Chỗ mô hình để ý** khi chấm thật/giả, thang màu riêng: đỏ = nhìn nhiều, xanh = ít để ý. Ô này chỉ cho
   biết vùng rộng (khá thô), còn chỗ bị sửa cụ thể xem ở ô 3.

**Lưu ý.** Mô hình học từ một số bộ video giả có sẵn (FF++, DFD). Video do AI tạo từ đầu, video qua
filter làm đẹp hoặc từ công cụ ghép mặt mới có thể bị nhận sai.
'''

THEME = gr.themes.Base(
    primary_hue='blue', secondary_hue='blue', neutral_hue='slate',
    font=['Segoe UI', 'system-ui', 'sans-serif'],
    font_mono=['Consolas', 'ui-monospace', 'monospace'],
).set(
    body_background_fill='#f5f7fa', body_background_fill_dark='#11141a',
    body_text_color='#17212f', body_text_color_dark='#edf0f5',
    body_text_color_subdued='#505c6d', body_text_color_subdued_dark='#adb6c4',
    background_fill_primary='#ffffff', background_fill_primary_dark='#191e26',
    background_fill_secondary='#f1f4f7', background_fill_secondary_dark='#232a34',
    border_color_primary='#dce2e9', border_color_primary_dark='#353e4b',
    block_label_background_fill='#ffffff', block_label_background_fill_dark='#191e26',
    block_label_text_color='#505c6d', block_label_text_color_dark='#adb6c4',
    input_shadow='none', input_shadow_dark='none',
    button_primary_background_fill='#2050aa', button_primary_background_fill_hover='#183f88',
    button_primary_background_fill_dark='#2050aa', button_primary_background_fill_hover_dark='#183f88',
    button_primary_text_color='white', button_primary_text_color_dark='white',
)

UPLOAD_VI = {
    'upload_text.drop_file': 'Kéo thả video vào đây',
    'upload_text.click_to_upload': 'chọn tệp',
    'common.or': 'hoặc',
}

HEADER = '''
<header class="demo-header" lang="vi">
  <h1>Phát hiện deepfake</h1>
  <p>Kiểm tra dấu hiệu chỉnh sửa khuôn mặt trong video</p>
</header>
'''

EMPTY_RESULT = '''
<div class="result-empty" role="status">
  <strong>Chưa có kết quả</strong>
  <p>Chọn video ở phần đầu vào rồi bấm <b>Phân tích video</b></p>
</div>
'''

VIDEO_LEGEND = '''
<div class="video-legend">
  <span><i class="legend-real"></i> Khung trông thật</span>
  <span><i class="legend-fake"></i> Khung nghi giả</span>
  <span><i class="legend-skipped"></i> Mặt nghiêng, bỏ qua</span>
  <span><i class="legend-mask"></i> Vùng nghi bị sửa</span>
</div>
'''

with gr.Blocks(title='Phát hiện deepfake', analytics_enabled=False) as app:
    gr.HTML(HEADER, padding=False, apply_default_css=False)
    with gr.Row(equal_height=False, elem_id='workspace'):
        with gr.Column(scale=3, min_width=300, elem_classes='workspace-card', elem_id='input-panel'):
            gr.Markdown('## Video đầu vào', elem_classes='section-title')
            # Dùng File để giữ hỗ trợ các codec OpenCV đọc được mà trình duyệt không phát được.
            video_in = gr.File(
                label='Tệp video', file_types=['video'], type='filepath', height=128, elem_id='video-upload',
            )
            if EXAMPLES:
                gr.Examples(
                    [[p] for p in EXAMPLES], [video_in], label='Video mẫu',
                    example_labels=[
                        EXAMPLE_NAMES.get(Path(p).parents[2].name, Path(p).parents[2].name)
                        for p in EXAMPLES
                    ], elem_id='sample-videos',
                )
            model_in = gr.Dropdown(
                choices=DEMO_CHOICES, value=DEMO_CHOICES[0][1] if DEMO_CHOICES else None, label='Mô hình',
                interactive=len(DEMO_CHOICES) > 1, elem_id='model-input',
            )
            with gr.Accordion('Tuỳ chọn phân tích', open=False):
                center_in = gr.Checkbox(
                    False, label='Ưu tiên người ở giữa khung hình',
                    info='Chỉ xét khuôn mặt có tâm nằm trong một phần ba giữa khung hình',
                )
                cascade_in = gr.Checkbox(
                    True, label='Chỉ tô vùng trên khung nghi giả', info='Giảm tô nhầm trên mặt thật',
                )
                frontal_in = gr.Checkbox(
                    True, label='Ưu tiên mặt chính diện',
                    info='Bỏ qua mặt quay quá khoảng 30° nếu có khung chính diện',
                )
            button = gr.Button(
                'Phân tích video', variant='primary', size='lg', interactive=bool(MODELS),
                elem_id='analyze-video',
            )
            if not MODELS:
                gr.Markdown('Chưa có mô hình khả dụng. Cần tệp `runs/<tên mô hình>/best.pt`.')

        with gr.Column(scale=7, min_width=360, elem_classes='workspace-card', elem_id='result-panel'):
            gr.Markdown('## Kết quả phân tích', elem_classes='section-title')
            verdict_out = gr.HTML(EMPTY_RESULT, padding=False, apply_default_css=False, elem_id='video-verdict')
            video_out = gr.Video(
                label='Video đã đánh dấu', interactive=False, visible=False,
                buttons=['download'], elem_id='result-video',
            )
            gr.HTML(VIDEO_LEGEND, padding=False, apply_default_css=False, elem_id='video-legend')
            why_out = gr.Markdown()

    with gr.Accordion('Cách đọc kết quả', open=False):
        gr.Markdown(HOW_TO_READ)
    with gr.Accordion('Thông tin kỹ thuật', open=False):
        stats_out = gr.Markdown('Số liệu theo video sẽ hiện sau khi phân tích.')
        why_detail_out = gr.Markdown()
        method_out = gr.Label(
            label='Kiểu giả mạo gần giống nhất trong 4 kiểu của FF++',
            num_top_classes=4, visible=False,
        )

    with gr.Column(elem_classes='workspace-card', elem_id='details-panel'):
        gr.Markdown('## Chi tiết kết quả', elem_classes='section-title')
        with gr.Tabs(elem_id='result-tabs'):
            with gr.Tab('Theo thời gian'):
                plot_out = gr.LinePlot(
                    x='Thời gian (giây)', y='Giá trị (%)', color='Chỉ số',
                    label='Điểm nghi giả và diện tích vùng tô', y_lim=[0, 100], height=320,
                    colors_in_legend=[],
                )
                plot_legend_out = gr.HTML(visible=False, padding=False, apply_default_css=False)
            with gr.Tab('Khung hình tiêu biểu'):
                gallery_out = gr.Gallery(
                    label='Ảnh mặt, bản đồ nghi ngờ, vùng tô và Grad-CAM (khi có)',
                    columns=1, height='auto', object_fit='contain', buttons=['download', 'fullscreen'],
                )
            with gr.Tab('Đánh giá mô hình'):
                reliab_out = gr.Markdown('Phân tích một video để xem kết quả đánh giá của mô hình đã dùng.')

    button.click(
        run, [video_in, model_in, cascade_in, frontal_in, center_in],
        [verdict_out, why_out, why_detail_out, method_out, stats_out, video_out, plot_out, gallery_out,
         reliab_out, plot_legend_out],
        show_progress_on=verdict_out, scroll_to_output=True,
    )

if __name__ == '__main__':
    app.launch(
        inbrowser=True, css_paths=[Path(__file__).with_name('demo.css')], theme=THEME,
        footer_links=[], i18n=gr.I18n(en=UPLOAD_VI, vi=UPLOAD_VI),
    )
