"""prepare: makes a small, degraded test picture. compare: checks the upscaled result against the original."""
import sys
import numpy as np
from PIL import Image
from skimage import data

original = Image.fromarray(data.chelsea()).crop((0, 0, 448, 300))
small = original.resize((224, 150), Image.LANCZOS)
if sys.argv[1] == "prepare":
    small.save("smoke-input.png")
else:
    result = Image.open("smoke-output.png").convert("RGB")
    if result.size != (896, 600):
        sys.exit(f"Wrong size {result.size}")
    a = np.asarray(result.resize(original.size, Image.LANCZOS), dtype=float)
    b = np.asarray(original, dtype=float)
    psnr = 10 * np.log10(255 ** 2 / ((a - b) ** 2).mean())
    print(f"Similarity to the original: {psnr:.1f} dB")
    sheet = Image.new("RGB", (1792, 600))
    sheet.paste(small.resize((896, 600), Image.BICUBIC), (0, 0))
    sheet.paste(result, (896, 0))
    sheet.save("smoke-compare.png")
    if psnr < 20:
        sys.exit("The result no longer looks like the original")
