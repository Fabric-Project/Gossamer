"""Runs VGGT-mu in numpy, step by step as its authors wrote it, and compares with what Gossamer computed. Slow, so use a few photos.

usage: python3 -I check-vggt-mu.py vggtmu.pt <folder that `gossamer dump-network` wrote>
"""
import importlib.util, json, math, os, sys
import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("convert", os.path.join(here, "convert-vggt-mu.py"))
convert = importlib.util.module_from_spec(spec); spec.loader.exec_module(convert)
W = {k: np.array(v) for k, v in convert.read(sys.argv[1]).items()}
folder = sys.argv[2]
info = json.load(open(folder + "/info.json"))
N, H, WIDTH = info["count"], info["height"], info["width"]
load = lambda name, *shape: np.fromfile(f"{folder}/{name}.bin", np.float32).reshape(shape)


def erf(x):  # Abramowitz and Stegun 7.1.26 is only good to 1e-7, enough for 32-bit numbers
    t = 1 / (1 + 0.3275911 * np.abs(x))
    return np.sign(x) * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * np.exp(-x * x))
gelu = lambda x: x * 0.5 * (1 + erf(x / math.sqrt(2)))
def linear(x, name): return x @ W[name + ".weight"].T + W[name + ".bias"]
def norm(x, name):
    m = x.mean(-1, keepdims=True)
    return (x - m) / np.sqrt(x.var(-1, keepdims=True) + 1e-5) * W[name + ".weight"] + W[name + ".bias"]
def rope(h, w, periods):
    y, x = np.meshgrid(np.arange(0.5, h) / max(h, w), np.arange(0.5, w) / max(h, w), indexing="ij")
    a = 2 * math.pi * (2 * np.stack([y.ravel(), x.ravel()], -1) - 1)[:, :, None] / periods
    a = np.tile(a.reshape(h * w, -1), 2)
    return np.sin(a), np.cos(a)
def turn(x, r):
    s, c = r; p = x.shape[-2] - len(s); a, b = np.split(x[..., p:, :], 2, -1)
    return np.concatenate([x[..., :p, :], x[..., p:, :] * c + np.concatenate([-b, a], -1) * s], -2)
def attention(x, name, heads, r=None):
    B, T, C = x.shape
    bias = W[name + ".qkv.bias"] * W[name + ".qkv.bias_mask"]
    q, k, v = (x @ W[name + ".qkv.weight"].T + bias).reshape(B, T, 3, heads, C // heads).transpose(2, 0, 3, 1, 4)
    if name + ".q_norm.weight" in W: q, k = norm(q, name + ".q_norm"), norm(k, name + ".k_norm")
    if r is not None: q, k = turn(q, r), turn(k, r)
    a = q @ k.swapaxes(-1, -2) / math.sqrt(C // heads)
    a = np.exp(a - a.max(-1, keepdims=True)); a /= a.sum(-1, keepdims=True)
    return linear((a @ v).transpose(0, 2, 1, 3).reshape(B, T, C), name + ".proj")
def block(x, name, heads, r=None, t=None):
    g = [1, 1, 1]
    if t is not None:
        f = W[name + ".depth_scale.freqs"]; e = np.concatenate([np.cos(t[0] * f), np.sin(t[0] * f), np.cos(t[1] * f), np.sin(t[1] * f)])
        e = linear(e, name + ".depth_scale.proj.0"); g = np.split(linear(e / (1 + np.exp(-e)), name + ".depth_scale.proj.2") + 1, 3)
    x = x + g[0] * W[name + ".ls1.gamma"] * attention(norm(x, name + ".norm1"), name + ".attn", heads, r)
    return g[2] * (x + g[1] * W[name + ".ls2.gamma"] * linear(gelu(linear(norm(x, name + ".norm2"), name + ".mlp.fc1")), name + ".mlp.fc2"))


worst = 0
def compare(what, mine, theirs):
    global worst
    d = np.linalg.norm(mine - theirs) / np.linalg.norm(theirs)
    worst = max(worst, d if np.isfinite(d) else np.inf)
    print(f"{what}: off by {100 * d:.3f}%, largest value {np.abs(theirs).max():.1f}, {np.isnan(mine).sum()} not a number")

rows, columns, P = H // 16, WIDTH // 16, H * WIDTH // 256
image = np.fromfile(folder + "/pixels.bin", np.uint8).reshape(N, H, WIDTH, 4)[..., :3].astype(np.float32) / 255
image = (image - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
squares = image.reshape(N, rows, 16, columns, 16, 3).transpose(0, 1, 3, 5, 2, 4).reshape(N, P, -1)
x = squares @ W["encoder.patch_embed.proj.weight"].reshape(768, -1).T + W["encoder.patch_embed.proj.bias"]
each = lambda a, n=N: np.broadcast_to(a.reshape(1, -1, a.shape[-1]), (n, a.size // a.shape[-1], a.shape[-1]))
x = np.concatenate([each(W["encoder.cls_token"]), each(W["encoder.storage_tokens"]), x], 1)
r = rope(rows, columns, W["encoder.rope_embed.periods"])
for layer in range(12): x = block(x, f"encoder.blocks.{layer}", 12, r)
x = norm(x, "encoder.norm")
compare("description of photos", load("embeddings", N, 768), x[:, 0])
x = linear(x[:, 5:], "encoder_proj")
s = np.concatenate([W["camera_token"], W["register_token"]], 2)[0]
x = np.concatenate([np.concatenate([s[:1], np.repeat(s[1:], N - 1, 0)]), x], 1)
r, ts = rope(rows, columns, W["rope.periods"]), [i / 11 for i in range(12)] + [1.0]
for i in range(12):
    frame = block(x, "frame_block", 6, r, ts[i:i + 2])
    x = block(frame.reshape(1, -1, 384), "global_block", 6, None, ts[i:i + 2]).reshape(frame.shape)
special = np.concatenate([frame, x], -1)[:, :17]
compare("special tokens", load("special", N, 17, 768), special)
y = norm(special, "camera_head.token_norm").reshape(1, -1, 768)
for layer in range(4): y = block(y, f"camera_head.trunk.{layer}", 16)
f = norm(y.reshape(N, 17, 768)[:, 0], "camera_head.trunk_norm")
compare("cameras", load("cameras", N, 9), linear(gelu(linear(f, "camera_head.camera_branch.0")), "camera_head.camera_branch.2"))
p = np.concatenate([np.repeat(f[:, None], N, 1), np.repeat(f[None], N, 0)], -1)
p = np.maximum(linear(np.maximum(linear(p, "rel_head.rel_backbone.0"), 0), "rel_head.rel_backbone.2"), 0)
theirs, mine = [linear(p, "rel_head.fc_rel_" + k) for k in ("t", "qvec", "l_params", "conf")], load("pairs", N, N, 29)
other = ~np.eye(N, dtype=bool)
for name, a, b in zip(("moves", "turns", "certainties", "confidences"), np.split(mine, [3, 7, 28], -1), theirs): compare("pairs, " + name, a[other], b[other])
print("largest difference %.3f%%" % (100 * worst))
