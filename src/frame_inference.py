"""Các bước suy luận trên khung hình cho demo video."""
import cv2
import numpy as np
import torch

import preprocess
from dataset import eval_transform

SCALE = 1.3


def face_square(box, shape):
    """Khung cắt mặt như dữ liệu train mới (clips_ff, clips_dfd): nới 1,3 lần rồi dịch vào
    trong frame để không có dải đen."""
    return preprocess.inside(preprocess.crop_box(box, SCALE), shape[1], shape[0])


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
