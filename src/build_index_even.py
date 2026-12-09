"""Index cho configs/b1_dfd_even.yaml: như data/index_b nhưng FF++ train lấy 32 khung cách đều (data/faces)
thay 4 đoạn × 8 khung liên tiếp; DFD train và mọi tập val/test/dfd giữ nguyên ảnh của index_b (clips_dfd),
để so với b1_dfd chỉ khác cách lấy khung của FF++ train.
Ảnh cách đều trùng tên với ảnh 4×8 (vd youtube/frames/071/0056.png) nên đường dẫn có tiền tố `even/`:
trên Kaggle notebook chép chúng vào /tmp/faces*/even/; ở máy nhà cần data/clips_dfd*/even → data/faces*.
Chạy: python src/build_index_even.py → data/index_be{,_c40}
"""
import os
import shutil

import pandas as pd

DFD = ('DFD', 'actors')

for sfx in ('', '_c40'):
    src, out = f'data/index_b{sfx}', f'data/index_be{sfx}'
    even = pd.read_csv(f'data/index_b{sfx}_faces_bak/train.csv', dtype=str, keep_default_na=False)
    clips = pd.read_csv(f'{src}/train.csv', dtype=str, keep_default_na=False)
    ff = even[~even.method.isin(DFD)].copy()
    for k in ('frame', 'mask'):
        ff[k] = ff[k].map(lambda p: 'even/' + p if p else p)
    train = pd.concat([ff, clips[clips.method.isin(DFD)]], ignore_index=True)
    # cùng video FF++ train, cùng video DFD train như index_b
    for m in (False, True):
        a = clips[clips.method.isin(DFD) == m].groupby('method').video.unique().map(set)
        b = train[train.method.isin(DFD) == m].groupby('method').video.unique().map(set)
        assert a.to_dict() == b.to_dict(), (sfx, m)
    for p in ff.frame.sample(200, random_state=0):
        assert os.path.isfile(os.path.join(f'data/faces{sfx}', p[5:])), p
    os.makedirs(out, exist_ok=True)
    train.to_csv(f'{out}/train.csv', index=False)
    for f in os.listdir(src):
        if f != 'train.csv':
            shutil.copyfile(f'{src}/{f}', f'{out}/{f}')
    print(out, len(train), 'khung train (FF++ cách đều', len(ff), '+ DFD', len(train) - len(ff), ')')
