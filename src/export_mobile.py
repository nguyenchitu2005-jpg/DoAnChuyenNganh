"""Export the binary classifier used by the Android app and check its ONNX output."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch

from evaluate import load_checkpoint


class MobileClassifier(torch.nn.Module):
    """Keep the Swin encoder, binary head and two-view average used by the desktop inference."""

    def __init__(self, model):
        super().__init__()
        self.backbone = model.net.backbone
        self.bin_head = model.bin_head

    def forward(self, face):
        views = torch.cat((face, torch.flip(face, dims=[3])), dim=0)
        spatial = self.backbone(views).feature_maps[-1]
        return self.bin_head(spatial.mean((2, 3))).sigmoid().mean(dim=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', default='runs/b1_dfd_even/best.pt')
    parser.add_argument('--output', type=Path, default=Path('mobile/app/build/offline-assets/b1_dfd_even.onnx'))
    args = parser.parse_args()

    torch.set_num_threads(4)
    model, cfg, _, _ = load_checkpoint(args.checkpoint, device=torch.device('cpu'))
    if any(branch is not None for branch in (model.cnn, model.freq, model.mouth)):
        raise ValueError('The mobile export expects the B1 classifier without additional branches')
    model.net.backbone.set_attn_implementation('eager')
    mobile = MobileClassifier(model).eval()
    size = cfg['image_size']
    if size != 224:
        raise ValueError('The Android preprocessor expects a 224×224 crop')
    torch.manual_seed(42)
    face = torch.randn(1, 3, size, size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        original = (model(face, with_cls=True)[1].sigmoid()
                    + model(face.flip(dims=[3]), with_cls=True)[1].sigmoid()) / 2
        torch.onnx.export(mobile, (face,), str(args.output), input_names=['face'],
                          output_names=['score'], opset_version=17, dynamo=False)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(str(args.output), options, providers=['CPUExecutionProvider'])
    feeds = {'face': face.numpy()}
    prediction = session.run(None, feeds)[0]
    np.testing.assert_allclose(prediction, original.numpy(), atol=1e-4, rtol=1e-4)
    times = []
    for _ in range(10):
        start = perf_counter()
        session.run(None, feeds)
        times.append((perf_counter() - start) * 1000)
    print(f'{args.output} · {args.output.stat().st_size / 1e6:.1f} MB · '
          f'CPU median on desktop: {np.median(times):.1f} ms (classifier only)')


if __name__ == '__main__':
    main()
