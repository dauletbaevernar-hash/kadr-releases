# Export RF-DETR-Seg (Apache-2.0, roboflow/rf-detr) to ONNX for Kadr, which runs it
# with tract. Bilinear sampling is written as gathers because tract runs those
# much faster than its generic GridSample; the result is numerically the same.
#
# usage: python export_rfdetr.py <n|s|m> <out dir>
# The pretrained COCO weights are downloaded by rfdetr itself (md5-checked).
import os, sys
from rfdetr import RFDETRSegNano, RFDETRSegSmall, RFDETRSegMedium
from rfdetr.models.ops.modules import ms_deform_attn as msda


def gather_sample(input, grid, padding_mode="zeros", align_corners=False):
    assert padding_mode == "zeros" and not align_corners
    n, c, h, w = input.shape
    gh, gw = grid.shape[1], grid.shape[2]
    ix = (grid[..., 0] + 1) * w / 2 - 0.5
    iy = (grid[..., 1] + 1) * h / 2 - 0.5
    x0 = ix.floor()
    y0 = iy.floor()
    fx = (ix - x0).unsqueeze(1)
    fy = (iy - y0).unsqueeze(1)
    flat = input.flatten(2)
    out = 0
    for dy, wy in ((0, 1 - fy), (1, fy)):
        for dx, wx in ((0, 1 - fx), (1, fx)):
            xx = x0 + dx
            yy = y0 + dy
            ok = ((xx >= 0) & (xx < w) & (yy >= 0) & (yy < h)).to(input.dtype).unsqueeze(1)
            idx = (yy.clamp(0, h - 1) * w + xx.clamp(0, w - 1)).long().flatten(1).unsqueeze(1).expand(n, c, -1)
            out = out + flat.gather(2, idx).view(n, c, gh, gw) * (wx * wy * ok)
    return out


msda.MSDeformAttn.grid_sample = staticmethod(gather_sample)
cls = {"n": RFDETRSegNano, "s": RFDETRSegSmall, "m": RFDETRSegMedium}[sys.argv[1]]
os.makedirs(sys.argv[2], exist_ok=True)
model = cls()
print(model.export(output_dir=sys.argv[2], format="onnx", verbose=False))
