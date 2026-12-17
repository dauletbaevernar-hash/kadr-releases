# Export EdgeTAM (Apache-2.0, facebookresearch/EdgeTAM) to four ONNX parts that
# Kadr runs with tract. The memory bank logic lives in Kadr; this file only
# turns fixed-shape pieces of the network into graphs.
#
#   enc.onnx    img [1,3,1024,1024] RGB 0..1 -> hr0 [1,32,256,256], hr1 [1,64,128,128], vis [1,256,64,64]
#   dec.onnx    pix, hr0, hr1, pt [1,1,2] (1024 px), lbl [1,1] (1 click, -1 none), nomem [1]
#               -> mask [1,1,256,256] logits, iou [1,3], ptr [1,256], score [1,1]
#   mem.onnx    vis, mask [1,1,256,256], binar [1] -> feat [1,512,64]
#   fuse.onnx   vis, mem [1,3584,64] (7 slots x 512), ptr [1,64,64] (16 pointers x 4), keymask [1,3648]
#               -> pix [1,256,64,64]
#
# usage: python export_edgetam.py <edgetam repo> <checkpoint> <out dir>
import math, os, sys

repo, ckpt, out = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, repo)
os.makedirs(out, exist_ok=True)

import sam2.modeling.backbones.timm as tb
_cm = tb.create_model
tb.create_model = lambda *a, **k: _cm(*a, **{**k, "pretrained": False})

import torch
import torch.nn.functional as F
from torch import nn


def sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **kw):
    s = (q @ k.transpose(-2, -1)) * (scale if scale is not None else 1.0 / math.sqrt(q.shape[-1]))
    if attn_mask is not None:
        s = s + attn_mask
    return torch.softmax(s, dim=-1) @ v


F.scaled_dot_product_attention = sdpa

from sam2.build_sam import build_sam2_video_predictor
from sam2.modeling.position_encoding import compute_axial_cis
from sam2.modeling.sam.transformer import RoPEAttention, RoPEAttentionv2

torch.set_grad_enabled(False)
model = build_sam2_video_predictor("configs/edgetam.yaml", ckpt, device="cpu").eval()

for _p in model.parameters():
    _p.requires_grad_(False)
NMEM = model.num_maskmem          # 7
NPTR = 16
MEMTOK = 512
PTRTOK = model.hidden_dim // model.mem_dim  # 4
assert NMEM == 7 and PTRTOK == 4


def rope(x, cos, sin):
    # x [B,H,N,D]; pairs (2i, 2i+1) rotate by angle i.
    b, h, n, d = x.shape
    x = x.reshape(b, h, n, d // 2, 2)
    a, c = x[..., 0], x[..., 1]
    return torch.stack((a * cos - c * sin, a * sin + c * cos), dim=-1).reshape(b, h, n, d)


def cs(freqs):
    return freqs.real.float().contiguous(), freqs.imag.float().contiguous()


# Rotary tables for the fixed shapes: 64x64 queries, memory blocks of 256 plain + 256 rotated tokens.
dim = model.memory_attention.layers[0].self_attn.internal_dim
cq, sq = cs(compute_axial_cis(dim=dim, end_x=64, end_y=64))
ck16, sk16 = cs(compute_axial_cis(dim=dim, end_x=16, end_y=16))
ones = torch.ones(MEMTOK - ck16.shape[0], dim // 2)
zeros = torch.zeros_like(ones)
ck = torch.cat([torch.cat([ones, ck16]) for _ in range(NMEM)] + [torch.ones(NPTR * PTRTOK, dim // 2)])
sk = torch.cat([torch.cat([zeros, sk16]) for _ in range(NMEM)] + [torch.zeros(NPTR * PTRTOK, dim // 2)])

KEYMASK = {}


def self_fwd(self, q, k, v, num_k_exclude_rope=0):
    q = self._separate_heads(self.q_proj(q), self.num_heads)
    k = self._separate_heads(self.k_proj(k), self.num_heads)
    v = self._separate_heads(self.v_proj(v), self.num_heads)
    q, k = rope(q, cq, sq), rope(k, cq, sq)
    return self.out_proj(self._recombine_heads(sdpa(q, k, v)))


def cross_fwd(self, q, k, v, num_k_exclude_rope=0, rope_k_repeat=-1):
    q = self._separate_heads(self.q_proj(q), self.num_heads)
    k = self._separate_heads(self.k_proj(k), self.num_heads)
    v = self._separate_heads(self.v_proj(v), self.num_heads)
    q, k = rope(q, cq, sq), rope(k, ck, sk)
    return self.out_proj(self._recombine_heads(sdpa(q, k, v, attn_mask=KEYMASK["m"])))


RoPEAttention.forward = self_fwd
from sam2.modeling.sam.prompt_encoder import PromptEncoder


def embed_points(self, points, labels, pad):
    points = points + 0.5
    if pad:
        points = torch.cat([points, torch.zeros((points.shape[0], 1, 2))], dim=1)
        labels = torch.cat([labels, -torch.ones((labels.shape[0], 1), dtype=labels.dtype)], dim=1)
    e = self.pe_layer.forward_with_coords(points, self.input_image_size)
    l = labels.float().unsqueeze(-1)
    e = torch.where(l == -1, self.not_a_point_embed.weight.view(1, 1, -1), e)
    for i in range(4):
        e = e + (l == i).float() * self.point_embeddings[i].weight.view(1, 1, -1)
    return e


PromptEncoder._embed_points = embed_points
RoPEAttentionv2.forward = cross_fwd

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


class Enc(nn.Module):
    def forward(self, img):
        o = model.forward_image((img - MEAN) / STD)
        f = o["backbone_fpn"]
        return f[0], f[1], f[2]


class Dec(nn.Module):
    def forward(self, pix, hr0, hr1, pt, lbl, nomem):
        pix = pix + nomem.view(1, 1, 1, 1) * model.no_mem_embed.view(1, -1, 1, 1)
        r = model._forward_sam_heads(
            backbone_features=pix,
            point_inputs={"point_coords": pt, "point_labels": lbl.to(torch.int32)},
            mask_inputs=None,
            high_res_features=[hr0, hr1],
            multimask_output=True,
        )
        _, _, ious, low, _, ptr, score = r
        return low, ious, ptr, score


class Mem(nn.Module):
    def forward(self, vis, mask, binar, score):
        hr = F.interpolate(mask, size=(1024, 1024), mode="bilinear", align_corners=False)
        b = binar.view(1, 1, 1, 1)
        m = b * (hr > 0).float() + (1 - b) * torch.sigmoid(hr)
        m = m * model.sigmoid_scale_for_mem_enc + model.sigmoid_bias_for_mem_enc
        o = model.memory_encoder(vis, m, skip_mask_sigmoid=True)
        feats, pos = o["vision_features"], o["vision_pos_enc"][0]
        if model.no_obj_embed_spatial is not None:
            app = (score > 0).float().view(1, 1, 1, 1)
            feats = feats + (1 - app) * model.no_obj_embed_spatial.view(1, -1, 1, 1)
        feats, pos = model.spatial_perceiver(feats, pos)
        return feats, pos


# Constant position tables.
img0 = torch.zeros(1, 3, 1024, 1024)
bo = model.forward_image(img0)
vis_pos = bo["vision_pos_enc"][-1]  # [1,256,64,64]
_, mpos = Mem()(bo["backbone_fpn"][2], torch.zeros(1, 1, 256, 256), torch.zeros(1), torch.ones(1, 1))
mpos = mpos[0]  # [512,64]
slot_pos = torch.cat([mpos + model.maskmem_tpos_enc[NMEM - s - 1].view(1, -1) for s in range(NMEM)])
mem_pos = torch.cat([slot_pos, torch.zeros(NPTR * PTRTOK, model.mem_dim)]).unsqueeze(1)  # [3648,1,64]
curr_pos = vis_pos.flatten(2).permute(2, 0, 1)  # [4096,1,256]


class Fuse(nn.Module):
    def forward(self, vis, mem, ptr, keymask):
        KEYMASK["m"] = keymask.view(1, 1, 1, -1)
        curr = vis.flatten(2).permute(2, 0, 1)
        memory = torch.cat([mem, ptr], dim=1).permute(1, 0, 2)
        o = model.memory_attention(
            curr=curr, curr_pos=curr_pos, memory=memory, memory_pos=mem_pos,
            num_obj_ptr_tokens=NPTR * PTRTOK, num_spatial_mem=NMEM,
        )
        return o.permute(1, 2, 0).reshape(1, model.hidden_dim, 64, 64)


class MemOnly(nn.Module):
    def forward(self, vis, mask, binar, score):
        return Mem()(vis, mask, binar, score)[0]


def export(mod, args, names, outs, path):
    torch.onnx.export(mod, args, os.path.join(out, path), input_names=names, output_names=outs,
                      opset_version=17, dynamo=False, do_constant_folding=True)
    print("wrote", path)


hr0, hr1, vis = Enc()(img0)
export(Enc(), (img0,), ["img"], ["hr0", "hr1", "vis"], "enc.onnx")
export(Dec(), (vis, hr0, hr1, torch.tensor([[[512.0, 512.0]]]), torch.ones(1, 1), torch.ones(1)),
       ["pix", "hr0", "hr1", "pt", "lbl", "nomem"], ["mask", "iou", "ptr", "score"], "dec.onnx")
export(MemOnly(), (vis, torch.zeros(1, 1, 256, 256), torch.ones(1), torch.ones(1, 1)),
       ["vis", "mask", "binar", "score"], ["feat"], "mem.onnx")
export(Fuse(), (vis, torch.zeros(1, NMEM * MEMTOK, 64), torch.zeros(1, NPTR * PTRTOK, 64), torch.zeros(1, NMEM * MEMTOK + NPTR * PTRTOK)),
       ["vis", "mem", "ptr", "keymask"], ["pix"], "fuse.onnx")
