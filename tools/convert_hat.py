"""Converts Real-HAT-GAN (sharper) to a Core ML model (run by the build).

HAT uses a few operations Core ML can't express, so they are rewritten here. The build fails
unless the rewritten and converted models give the same picture as the original.
"""
import hashlib
import sys
import types
import urllib.request

import coremltools as ct
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

CODE_URL = ("https://raw.githubusercontent.com/XPixelGroup/HAT/"
            "1638a9a822581657811867bf670717f8371fc3e5/hat/archs/hat_arch.py")
CODE_SHA256 = "81d8cecf491975246c9ebb20480898c656f59de020f38b05daa68741e426117f"
# Mirror of the authors' weights (Apache 2.0).
WEIGHTS_URL = "https://huggingface.co/Acly/hat/resolve/main/Real_HAT_GAN_sharper.pth"
WEIGHTS_SHA256 = "5800b67136006eb8cab3b4ed7c8d73b6a195bb18e6cc709b674f9aa069c00271"

TILE = 192  # smaller than the other models, to keep memory use down
WINDOW = 16


def download(url, checksum):
    path, _ = urllib.request.urlretrieve(url)
    with open(path, "rb") as handle:
        found = hashlib.sha256(handle.read()).hexdigest()
    if found != checksum:
        sys.exit(f"{url}: expected checksum {checksum}, got {found}")
    return path


def load_architecture():
    """Imports the authors' model code, standing in for the one library it needs from basicsr."""
    class Registry:
        def register(self):
            return lambda cls: cls

    stubs = {
        "basicsr": {}, "basicsr.utils": {}, "basicsr.archs": {},
        "basicsr.utils.registry": {"ARCH_REGISTRY": Registry()},
        "basicsr.archs.arch_util": {
            "to_2tuple": lambda v: v if isinstance(v, tuple) else (v, v),
            "trunc_normal_": nn.init.trunc_normal_,
        },
    }
    for name, contents in stubs.items():
        module = types.ModuleType(name)
        module.__dict__.update(contents)
        sys.modules[name] = module

    with open(download(CODE_URL, CODE_SHA256)) as handle:
        source = handle.read()
    arch = types.ModuleType("hat_arch")
    exec(compile(source, "hat_arch.py", "exec"), arch.__dict__)
    return arch


# Core ML allows at most five dimensions, and each tile is a batch of one.
def window_partition(x, window_size):
    b, h, w, c = (int(n) for n in x.shape)  # fixed sizes convert more reliably
    x = x.reshape(b * (h // window_size), window_size, w // window_size, window_size, c)
    return x.permute(0, 2, 1, 3, 4).reshape(-1, window_size, window_size, c)


def window_reverse(windows, window_size, h, w):
    c = int(windows.shape[-1])
    x = windows.reshape(h // window_size, w // window_size, window_size, window_size, c)
    return x.permute(0, 2, 1, 3, 4).reshape(1, h, w, c)


def roll(x, shifts, dims):
    """torch.roll as a fixed lookup. Every rolled side is one tile long."""
    for shift, dim in zip(shifts, dims):
        order = torch.from_numpy(np.roll(np.arange(TILE, dtype=np.int64), shift).copy())
        x = x.index_select(dim, order)
    return x


def make_compatible(arch, model):
    mask = model.calculate_mask((TILE, TILE))
    model.calculate_mask = lambda size: mask

    def forward_features(self, x):
        size = (TILE, TILE)
        params = {"attn_mask": mask, "rpi_sa": self.relative_position_index_SA,
                  "rpi_oca": self.relative_position_index_OCA}
        x = self.patch_embed(x)
        for layer in self.layers:
            x = layer(x, size, params)
        return self.patch_unembed(self.norm(x), size)

    model.forward_features = types.MethodType(forward_features, model)
    arch.window_partition = window_partition
    arch.window_reverse = window_reverse
    torch.roll = roll

    # The overlapping windows: a fixed lookup instead of nn.Unfold.
    blocks = [m for m in model.modules() if isinstance(m, arch.OCAB)]
    side = blocks[0].overlap_win_size
    pad = (side - WINDOW) // 2
    padded = TILE + 2 * pad
    starts = torch.arange(TILE // WINDOW) * WINDOW
    corners = (starts[:, None] * padded + starts[None, :]).reshape(-1)
    offsets = (torch.arange(side)[:, None] * padded + torch.arange(side)[None, :]).reshape(-1)
    index = (corners[:, None] + offsets[None, :]).reshape(-1)

    def overlap_forward(self, x, size, rpi):
        h, w = size
        c = self.dim
        shortcut = x
        x = self.norm1(x).reshape(1, h, w, c)
        qkv = self.qkv(x).reshape(1, h, w, 3, c).permute(3, 0, 4, 1, 2)
        q = window_partition(qkv[0].permute(0, 2, 3, 1), WINDOW).reshape(-1, WINDOW * WINDOW, c)
        kv = torch.cat((qkv[1], qkv[2]), dim=1)
        kv = F.pad(kv, (pad, pad, pad, pad)).reshape(2 * c, padded * padded)
        kv = kv.index_select(1, index).reshape(2, c, -1, side * side).permute(0, 2, 3, 1)

        windows = q.shape[0]
        d = c // self.num_heads
        q = q.reshape(windows, WINDOW * WINDOW, self.num_heads, d).permute(0, 2, 1, 3)
        k = kv[0].reshape(windows, side * side, self.num_heads, d).permute(0, 2, 1, 3)
        v = kv[1].reshape(windows, side * side, self.num_heads, d).permute(0, 2, 1, 3)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[rpi.view(-1)].reshape(WINDOW * WINDOW, side * side, -1)
        attn = self.softmax(attn + bias.permute(2, 0, 1).unsqueeze(0))
        out = (attn @ v).transpose(1, 2).reshape(windows, WINDOW, WINDOW, c)
        x = window_reverse(out, WINDOW, h, w).reshape(1, h * w, c)
        x = self.proj(x) + shortcut
        return x + self.mlp(self.norm2(x))

    for block in blocks:
        block.forward = types.MethodType(overlap_forward, block)


class ImageWrapper(nn.Module):
    """Takes 0..1 RGB from Core ML and returns 0..255 RGB."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.clamp(self.net(x), 0.0, 1.0) * 255.0


def test_picture():
    y, x = np.mgrid[0:TILE, 0:TILE]
    red = 40 + x * 175 // TILE
    green = 40 + y * 175 // TILE
    blue = np.where(((x // 12) + (y // 12)) % 2, 200, 60)  # hard edges, to exercise detail
    return Image.fromarray(np.stack([red, green, blue], axis=2).astype(np.uint8))


def main(folder):
    arch = load_architecture()
    model = arch.HAT(
        upscale=4, in_chans=3, img_size=64, window_size=WINDOW, compress_ratio=3, squeeze_factor=30,
        conv_scale=0.01, overlap_ratio=0.5, img_range=1.0, depths=[6] * 6, embed_dim=180,
        num_heads=[6] * 6, mlp_ratio=2, upsampler="pixelshuffle", resi_connection="1conv")
    state = torch.load(download(WEIGHTS_URL, WEIGHTS_SHA256), map_location="cpu", weights_only=True)
    model.load_state_dict(state["params_ema"], strict=True)
    model.eval()

    picture = test_picture()
    example = torch.from_numpy(np.asarray(picture, dtype=np.float32) / 255).permute(2, 0, 1)[None]
    wrapped = ImageWrapper(model).eval()
    with torch.no_grad():
        original = wrapped(example)
        make_compatible(arch, model)
        rewritten = wrapped(example)
        drift = (original - rewritten).abs().mean().item()
        print(f"Rewritten model differs from the original by {drift:.3f} of 255")
        if drift > 0.5:
            sys.exit("Rewritten HAT doesn't match the original")
        traced = torch.jit.trace(wrapped, example, check_trace=False)
    expected = rewritten[0].permute(1, 2, 0).numpy()

    # Half precision is smaller and faster; fall back to full precision if it changes the picture.
    for precision in (ct.precision.FLOAT16, ct.precision.FLOAT32):
        converted = ct.convert(
            traced,
            inputs=[ct.ImageType(name="input", shape=example.shape, scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
            outputs=[ct.ImageType(name="output", color_layout=ct.colorlayout.RGB)],
            compute_precision=precision,
            minimum_deployment_target=ct.target.iOS17,
        )
        result = np.asarray(converted.predict({"input": picture})["output"].convert("RGB"), dtype=np.float32)
        error = np.abs(result - expected).mean()
        print(f"{precision}: converted model differs by {error:.2f} of 255")
        if error <= 3:
            converted.author = "Xiangyu Chen et al. (HAT)"
            converted.license = "Apache 2.0"
            converted.save(f"{folder}/HATMax.mlpackage")
            return
    sys.exit("Converted HAT gives wrong output")


if __name__ == "__main__":
    main(sys.argv[1])
