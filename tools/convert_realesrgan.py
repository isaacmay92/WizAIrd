"""Converts the official Real-ESRGAN x4plus weights to a Core ML model (run by the build)."""
import hashlib
import sys
import urllib.request

import coremltools as ct
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
SHA256 = "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1"
TILE = 256

# Small model used for video, where the full one is far too slow.
FAST_URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
FAST_SHA256 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"


class DenseBlock(nn.Module):
    def __init__(self, nf=64, gc=32):
        super().__init__()
        self.conv1 = nn.Conv2d(nf, gc, 3, 1, 1)
        self.conv2 = nn.Conv2d(nf + gc, gc, 3, 1, 1)
        self.conv3 = nn.Conv2d(nf + 2 * gc, gc, 3, 1, 1)
        self.conv4 = nn.Conv2d(nf + 3 * gc, gc, 3, 1, 1)
        self.conv5 = nn.Conv2d(nf + 4 * gc, nf, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        return self.conv5(torch.cat((x, x1, x2, x3, x4), 1)) * 0.2 + x


class RRDB(nn.Module):
    def __init__(self):
        super().__init__()
        self.rdb1, self.rdb2, self.rdb3 = DenseBlock(), DenseBlock(), DenseBlock()

    def forward(self, x):
        return self.rdb3(self.rdb2(self.rdb1(x))) * 0.2 + x


class RRDBNet(nn.Module):
    def __init__(self, nf=64, blocks=23):
        super().__init__()
        self.conv_first = nn.Conv2d(3, nf, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB() for _ in range(blocks)])
        self.conv_body = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_hr = nn.Conv2d(nf, nf, 3, 1, 1)
        self.conv_last = nn.Conv2d(nf, 3, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=False)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2.0, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2.0, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


class CompactNet(nn.Module):
    """SRVGGNetCompact, as used by realesr-general-x4v3."""

    def __init__(self, nf=64, convs=32):
        super().__init__()
        layers = [nn.Conv2d(3, nf, 3, 1, 1), nn.PReLU(nf)]
        for _ in range(convs):
            layers += [nn.Conv2d(nf, nf, 3, 1, 1), nn.PReLU(nf)]
        layers.append(nn.Conv2d(nf, 3 * 16, 3, 1, 1))
        self.body = nn.ModuleList(layers)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        return F.pixel_shuffle(out, 4) + F.interpolate(x, scale_factor=4.0, mode="nearest")


class ImageWrapper(nn.Module):
    """Core ML image outputs expect values from 0 to 255."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return torch.clamp(self.net(x), 0.0, 1.0) * 255.0


def convert(url, checksum, net, key, destination):
    weights, _ = urllib.request.urlretrieve(url)
    with open(weights, "rb") as handle:
        if hashlib.sha256(handle.read()).hexdigest() != checksum:
            sys.exit("Model download doesn't match the expected checksum")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    net.load_state_dict(state[key], strict=True)
    model = ImageWrapper(net).eval()

    example = torch.rand(1, 3, TILE, TILE)
    with torch.no_grad():
        traced = torch.jit.trace(model, example)
    converted = ct.convert(
        traced,
        inputs=[ct.ImageType(name="input", shape=example.shape, scale=1 / 255.0, color_layout=ct.colorlayout.RGB)],
        outputs=[ct.ImageType(name="output", color_layout=ct.colorlayout.RGB)],
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.iOS17,
    )
    converted.author = "Xintao Wang et al. (Real-ESRGAN)"
    converted.license = "BSD 3-Clause"
    converted.save(destination)

    # Sanity check: a smooth gradient should come back looking about the same.
    ramp = np.linspace(40, 215, TILE, dtype=np.uint8)
    picture = Image.fromarray(np.stack([np.tile(ramp, (TILE, 1))] * 3, axis=2))
    result = np.asarray(converted.predict({"input": picture})["output"].convert("RGB"), dtype=np.float32)
    expected = np.asarray(picture.resize((TILE * 4, TILE * 4), Image.BICUBIC), dtype=np.float32)
    error = np.abs(result - expected).mean()
    print(f"{destination}: mean difference on test gradient {error:.2f}")
    if error > 12:
        sys.exit("Converted model gives wrong output")


if __name__ == "__main__":
    folder = sys.argv[1]
    convert(URL, SHA256, RRDBNet(), "params_ema", f"{folder}/RealESRGAN.mlpackage")
    convert(FAST_URL, FAST_SHA256, CompactNet(), "params", f"{folder}/RealESRGANFast.mlpackage")
